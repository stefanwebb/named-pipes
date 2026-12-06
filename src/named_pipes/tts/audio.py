"""
© 2025–2026, Stefan Webb. Some Rights Reserved.

Except where otherwise noted, this work is licensed under a
Creative Commons Attribution-ShareAlike 4.0 International License
https://creativecommons.org/licenses/by-sa/4.0/deed.en

Audio output for the TTS server.

``SpeakerPlayer`` plays chunks through ``sounddevice`` at exactly playback
rate and pads underruns with silence, as the original server did, and adds
``clear()`` so ``cancel`` can stop speech mid-sentence.

``SpeakerPlayer.tap`` receives every block exactly as it goes to the device —
speech and the silence between it — with the time it will be heard. The TTS
server points it at a shared-memory ring so an echo canceller in another
process knows what the loudspeaker is playing.

``NullPlayer`` is used when speakers are off (headless servers, tests, or
clients that take PCM over the pipe). It reports speech start/end from the
synthesis timeline instead of playback.
"""

from __future__ import annotations

import queue
import threading
import time
from collections.abc import Callable

import numpy as np

from named_pipes.pipes.ring import StreamClock

StartCallback = Callable[[str | None], None]
EndCallback = Callable[[str | None, bool], None]
#: ``tap(block, play_time)``: a block as sent to the device and the Unix time
#: its first sample is heard. Called on the audio thread: must not block.
TapCallback = Callable[[np.ndarray, float], None]


def resample(pcm: np.ndarray, src_rate: int, dst_rate: int) -> np.ndarray:
    """Linear-interpolation resample (adequate for speech playback)."""
    if src_rate == dst_rate or pcm.size == 0:
        return pcm
    n_out = max(1, round(len(pcm) * dst_rate / src_rate))
    x_old = np.linspace(0.0, 1.0, num=len(pcm), endpoint=False)
    x_new = np.linspace(0.0, 1.0, num=n_out, endpoint=False)
    return np.interp(x_new, x_old, pcm).astype(np.float32)


def _fire(fn, *args) -> None:
    # Never block the audio thread on pipe I/O.
    threading.Thread(target=fn, args=args, daemon=True).start()


class NullPlayer:
    """Tracks speaking state without playing anything."""

    def __init__(self, on_start: StartCallback, on_end: EndCallback):
        self._on_start = on_start
        self._on_end = on_end
        self._lock = threading.Lock()
        self._current: str | None = None
        self.sample_rate: int | None = None

    @property
    def is_speaking(self) -> bool:
        return self._current is not None

    def start(self, sample_rate: int) -> None:
        self.sample_rate = sample_rate

    def enqueue(self, utterance_id: str | None, pcm: np.ndarray, rate: int) -> None:
        with self._lock:
            if self._current == utterance_id:
                return
            self._current = utterance_id
        self._on_start(utterance_id)

    def end_utterance(self, utterance_id: str | None) -> None:
        with self._lock:
            if self._current != utterance_id:
                return
            self._current = None
        self._on_end(utterance_id, False)

    def clear(self) -> str | None:
        """Stop; return the id that was speaking (if any)."""
        with self._lock:
            uid, self._current = self._current, None
        return uid

    def played_seconds(self, utterance_id: str | None) -> float | None:
        """Nothing is played here, so how much was heard is not known."""
        return None

    def close(self) -> None:
        pass


class SpeakerPlayer:
    """Plays chunks through the default output device."""

    def __init__(
        self,
        on_start: StartCallback,
        on_end: EndCallback,
        blocksize: int = 1024,
        device=None,
    ):
        self._on_start = on_start
        self._on_end = on_end
        self._blocksize = blocksize
        self._device = device
        self._queue: queue.Queue[tuple[str | None, np.ndarray]] = queue.Queue()
        self._lock = threading.Lock()
        self._remainder = np.zeros(0, dtype=np.float32)
        self._remainder_uid: str | None = None
        self._speaking_uid: str | None = None
        self._is_speaking = False
        # Frames of `_played_uid` handed to the device so far.
        self._played_uid: str | None = None
        self._played_frames = 0
        self._stream = None
        self.sample_rate: int | None = None
        self.tap: TapCallback | None = None
        self._clock = StreamClock()
        self._latency = 0.0

    @property
    def is_speaking(self) -> bool:
        return self._is_speaking

    def start(self, sample_rate: int) -> None:
        import sounddevice as sd

        self.sample_rate = sample_rate
        self._stream = sd.OutputStream(
            samplerate=sample_rate,
            channels=1,
            dtype="float32",
            blocksize=self._blocksize,
            device=self._device,
            callback=self._callback,
        )
        try:
            self._latency = float(self._stream.latency)
        except Exception:
            self._latency = 0.0
        self._stream.start()

    def enqueue(self, utterance_id: str | None, pcm: np.ndarray, rate: int) -> None:
        if self.sample_rate and rate != self.sample_rate:
            pcm = resample(pcm, rate, self.sample_rate)
        self._queue.put((utterance_id, pcm))

    def end_utterance(self, utterance_id: str | None) -> None:
        pass  # speech_end comes from the callback when the queue drains

    def clear(self) -> str | None:
        with self._lock:
            while True:
                try:
                    self._queue.get_nowait()
                except queue.Empty:
                    break
            self._remainder = np.zeros(0, dtype=np.float32)
            uid = self._speaking_uid if self._is_speaking else None
            self._is_speaking = False
            self._speaking_uid = None
        return uid

    def played_seconds(self, utterance_id: str | None) -> float | None:
        """Seconds of *utterance_id* that have come out of the loudspeaker.

        Counts the frames handed to the device, less the device's output
        latency: those last frames have not been heard yet. Still valid after
        :meth:`clear`, until another utterance starts playing.
        """
        with self._lock:
            if not self.sample_rate or utterance_id != self._played_uid:
                return 0.0
            return max(0.0, self._played_frames / self.sample_rate - self._latency)

    def _callback(self, outdata, frames, _time, _status) -> None:
        out = np.zeros(frames, dtype=np.float32)
        pos = 0
        with self._lock:
            while pos < frames:
                if self._remainder.size:
                    if not self._is_speaking:
                        self._is_speaking = True
                        self._speaking_uid = self._remainder_uid
                        _fire(self._on_start, self._speaking_uid)
                    take = min(frames - pos, self._remainder.size)
                    if self._remainder_uid != self._played_uid:
                        self._played_uid = self._remainder_uid
                        self._played_frames = 0
                    self._played_frames += take
                    out[pos : pos + take] = self._remainder[:take]
                    self._remainder = self._remainder[take:]
                    pos += take
                    continue
                try:
                    uid, chunk = self._queue.get_nowait()
                except queue.Empty:
                    break  # underrun: pad with silence
                self._remainder = chunk
                self._remainder_uid = uid
            if self._is_speaking and not self._remainder.size and self._queue.empty():
                self._is_speaking = False
                _fire(self._on_end, self._speaking_uid, False)
        outdata[:, 0] = out
        tap = self.tap
        if tap is not None:
            try:
                tap(out, self._play_time(_time))
            except Exception:
                self.tap = None  # never let a tap break playback

    def _play_time(self, time_info) -> float:
        """Unix time at which the block being filled reaches the loudspeaker."""
        now = time.time()
        try:
            dac = float(time_info.outputBufferDacTime)
            current = float(time_info.currentTime)
        except AttributeError:
            return now + self._latency
        if dac <= 0.0 or current <= 0.0:
            return now + self._latency
        return self._clock.unix(dac, current, now)

    def close(self) -> None:
        if self._stream is not None:
            self._stream.stop()
            self._stream.close()
            self._stream = None
