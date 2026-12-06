"""© 2025–2026, Stefan Webb. Some Rights Reserved.

Except where otherwise noted, this work is licensed under a
Creative Commons Attribution-ShareAlike 4.0 International License
https://creativecommons.org/licenses/by-sa/4.0/deed.en

Far-end reference sources for echo cancellation.

A reference answers one question: *what was the loudspeaker playing while the
microphone captured samples* ``[start, start + n)``? Positions are microphone
sample indices (16 kHz, counted from the start of the capture session), so the
canceller can ask for any stretch — the block it is cancelling, or a second of
history when it measures the echo's delay.

:class:`RingReference` reads another process's playback from a
:class:`~named_pipes.pipes.ring.SharedAudioRing` (the TTS server publishes
one). The two processes are independent: the ring may not exist yet, may be
re-created when the TTS server restarts, and runs on another sample clock.
The reference attaches when the ring appears, lines the two streams up by
wall-clock timestamps, and re-synchronises when either side skips.

:class:`ArrayReference` serves a signal held in memory, for files and tests.
"""

from __future__ import annotations

import time

import numpy as np

from named_pipes.pipes.ring import RingError, SharedAudioRing, ring_path
from named_pipes.stt.aec.resample import PHASES, SincInterpolator
from named_pipes.stt.pipeline.base import SAMPLE_RATE

#: Seconds between attempts to (re)open a ring and between health checks.
_POLL_S = 0.5
#: A change this large in the offset between where we read and where the
#: timestamps say we should read means one of the streams skipped.
_SLIP_S = 0.1


def resolve_ring_path(reference: str) -> str:
    """A ring path, or a tool name to take the playback ring of."""
    if "/" in reference or reference.endswith(".ring"):
        return reference
    return ring_path(reference)


class Reference:
    """Far-end signal addressed by microphone sample index."""

    #: Incremented whenever the alignment jumped; the canceller then treats
    #: its echo-path estimate as stale.
    generation: int = 0

    def hint(self, index: int, unix_time: float) -> None:
        """Microphone sample ``index`` was captured at ``unix_time``."""

    def fetch(self, start: int, n: int, probe: bool = False) -> np.ndarray:
        """Far-end samples for microphone samples ``[start, start + n)``;
        zeros wherever nothing is known. ``probe=True`` marks a look at
        history or ahead that is not part of the running stream."""
        raise NotImplementedError

    def shift(self, samples: int) -> None:
        """Delay the reference by ``samples`` from now on (negative: advance)."""

    def reset(self) -> None:
        """The microphone stream restarted: forget the alignment."""

    def describe(self) -> dict:
        return {}

    def close(self) -> None:
        pass


class ArrayReference(Reference):
    """A far-end signal held in memory, at the pipeline's sample rate.

    ``offset`` is the microphone sample index at which ``signal[0]`` plays.
    """

    def __init__(self, signal, offset: int = 0):
        self.signal = np.asarray(signal, dtype=np.float32).reshape(-1)
        self.offset = int(offset)
        self._shift = 0

    def fetch(self, start: int, n: int, probe: bool = False) -> np.ndarray:
        out = np.zeros(n, dtype=np.float32)
        src = start - self.offset - self._shift
        lo, hi = max(src, 0), min(src + n, len(self.signal))
        if hi > lo:
            out[lo - src : hi - src] = self.signal[lo:hi]
        return out

    def shift(self, samples: int) -> None:
        self._shift += int(samples)

    def describe(self) -> dict:
        return {"source": "array", "connected": True, "shift": self._shift}


class RingReference(Reference):
    """Reads the far end from a playback ring written by another process.

    Args:
        reference: ring path, or a tool name (``"tts"`` →
            ``/tmp/tool-tts.playback.ring``).
        clock: time source, replaceable in tests.
    """

    def __init__(self, reference: str = "tts", clock=time.time):
        self.path = resolve_ring_path(reference)
        self._clock = clock
        self._ring: SharedAudioRing | None = None
        self._interp: SincInterpolator | None = None
        self._last_poll = float("-inf")
        self._seen_pos = -1
        self._hint: tuple[int, float] | None = None
        self._synced = False
        self._m0 = 0
        self._f0 = 0.0
        self._slip0: float | None = None
        self.generation = 0
        self.late = 0
        self.resyncs = 0

    # ------------------------------------------------------------------
    # Attaching
    # ------------------------------------------------------------------

    @property
    def connected(self) -> bool:
        return self._ring is not None

    def _detach(self) -> None:
        if self._ring is not None:
            self._ring.close()
            self._ring = None
        self._interp = None
        self._lose_sync()

    def _lose_sync(self) -> None:
        if self._synced:
            self.generation += 1
        self._synced = False
        self._slip0 = None

    def _poll(self, now: float) -> None:
        """Attach to the ring if it has appeared; drop it if it has gone.

        ``now`` is the capture time of the audio being processed, so the
        polling rate follows the audio (and simulated time in tests).
        """
        if abs(now - self._last_poll) < _POLL_S:
            return
        self._last_poll = now
        ring = self._ring
        if ring is not None:
            snap = ring.snapshot()
            if snap is None or snap.closed or ring.replaced():
                self._detach()
            elif snap.write_pos == self._seen_pos and not ring.writer_alive():
                self._detach()  # the writer crashed and left its file behind
            else:
                self._seen_pos = snap.write_pos
        if self._ring is None:
            try:
                self._ring = SharedAudioRing.open(self.path)
            except (RingError, ValueError, OSError):
                return
            if not self._ring.writer_alive():
                self._ring.close()  # left behind by a server that crashed
                self._ring = None
                return
            self._seen_pos = -1
            self._interp = SincInterpolator(self._ring.sample_rate, SAMPLE_RATE)

    # ------------------------------------------------------------------
    # Alignment
    # ------------------------------------------------------------------

    def hint(self, index: int, unix_time: float) -> None:
        self._hint = (int(index), float(unix_time))

    def _time_of(self, index: int) -> float:
        if self._hint is None:
            return self._clock()
        m, t = self._hint
        return t + (index - m) / SAMPLE_RATE

    def _frame_by_clock(self, snap, index: int) -> float:
        """Ring frame the timestamps say was playing at microphone ``index``."""
        t = self._time_of(index)
        frame = snap.frame_at(t, self._ring.sample_rate)
        if frame is None:
            # No timestamps in the ring: assume the newest frame is playing now.
            frame = snap.write_pos - (self._clock() - t) * self._ring.sample_rate
        return frame

    def _position(self, index: int) -> float:
        return self._f0 + (index - self._m0) * self._interp.ratio

    def _sync(self, snap, index: int, keep_offset: bool = False) -> None:
        frame = self._frame_by_clock(snap, index)
        if keep_offset and self._slip0 is not None:
            frame += self._slip0
        self._m0 = index
        # Snap to the interpolator's phase grid: exact for the common rates.
        self._f0 = float(np.rint(frame * PHASES) / PHASES)
        self._synced = True
        self.resyncs += 1
        if not keep_offset:
            self._slip0 = None

    def fetch(self, start: int, n: int, probe: bool = False) -> np.ndarray:
        out = np.zeros(n, dtype=np.float32)
        if not probe:
            self._poll(self._time_of(start))
        ring = self._ring
        if ring is None or n <= 0:
            return out
        snap = ring.snapshot()
        if snap is None:
            return out
        rate = ring.sample_rate
        if probe:
            if not self._synced:
                return out
        elif not self._synced:
            self._sync(snap, start)
        else:
            # Where we read against where the clock says we should. The gap
            # itself is unknown latency and fine; a *change* in it means the
            # ring writer or the microphone stream skipped.
            slip = self._position(start) - self._frame_by_clock(snap, start)
            if self._slip0 is None:
                self._slip0 = slip
            elif abs(slip - self._slip0) > _SLIP_S * rate:
                self.generation += 1
                self._sync(snap, start, keep_offset=True)
            else:
                self._slip0 += 0.01 * (slip - self._slip0)
        first = self._position(start)
        lo, hi = self._interp.span(first, n)
        if lo < snap.write_pos - ring.capacity:
            # We fell more than the ring's length behind.
            if not probe:
                self._lose_sync()
            return out
        if lo >= snap.write_pos:
            if not probe:
                self.late += n
            return out
        frames, vlo, vhi = ring.read(lo, hi - lo)
        if vlo > max(lo, 0) or vhi <= vlo:  # lapped while copying
            return out
        mono = frames.mean(axis=1) if ring.channels > 1 else frames[:, 0]
        if vhi < hi:
            # The newest frames are not written yet; the samples that need
            # them stay silent rather than being interpolated from zeros.
            ok = int(np.floor((vhi - self._interp.half - first) / self._interp.ratio))
            ok = max(min(ok, n), 0)
            if not probe:
                self.late += n - ok
            if ok:
                out[:ok] = self._interp(mono, lo, first, ok)
            return out
        if self._interp.identity and first == np.floor(first):
            a = int(first) - lo
            return mono[a : a + n].astype(np.float32, copy=True)
        return self._interp(mono, lo, first, n)

    def shift(self, samples: int) -> None:
        if self._interp is None:
            return
        delta = samples * self._interp.ratio
        self._f0 -= delta
        if self._slip0 is not None:
            self._slip0 -= delta

    def reset(self) -> None:
        self._hint = None
        self._lose_sync()

    def describe(self) -> dict:
        ring = self._ring
        return {
            "source": self.path,
            "connected": ring is not None,
            "sample_rate": ring.sample_rate if ring is not None else None,
            "synced": self._synced,
            "resyncs": self.resyncs,
            "late_samples": self.late,
        }

    def close(self) -> None:
        self._detach()
