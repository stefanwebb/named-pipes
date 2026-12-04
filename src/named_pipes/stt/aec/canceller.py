"""© 2025–2026, Stefan Webb. Some Rights Reserved.

Except where otherwise noted, this work is licensed under a
Creative Commons Attribution-ShareAlike 4.0 International License
https://creativecommons.org/licenses/by-sa/4.0/deed.en

KalmanEchoCanceller — the ``aec="kalman"`` pipeline component.

Dependency-free (NumPy) acoustic echo cancellation in three parts:

1. **Reference.** What the loudspeaker plays, read from the TTS server's
   playback ring (:mod:`named_pipes.stt.aec.reference`) and resampled to
   16 kHz.
2. **Linear filter.** A partitioned-block frequency-domain Kalman filter
   (:mod:`named_pipes.stt.aec.kalman`) models the loudspeaker → room →
   microphone path and subtracts the echo it predicts.
3. **Residual echo suppressor.** A spectral post-filter
   (:mod:`named_pipes.stt.aec.suppressor`) removes what a linear model cannot.

The echo's bulk delay is measured from the audio (GCC-PHAT) and the reference
is re-aligned whenever the echo would fall outside the filter, so the device
latencies do not have to be known and may drift.

Two guards cover what the filter cannot notice by itself. If the delay
estimate clearly hears the far end in the microphone and the filter's output
still holds most of it, the filter is re-opened (it had settled on "no echo":
the user was on headphones). If the filter ever makes the microphone louder,
it starts over.

While the far end is silent the canceller does almost no work and passes the
microphone through unchanged (delayed by ``delay_ms``).

Validated on simulated rooms only (see ``tests/test_stt_aec_*.py``); real
loudspeakers, microphones and drivers will differ. ``describe()``/``stats()``
report what the canceller measures on your hardware.
"""

from __future__ import annotations

import time

import numpy as np

from named_pipes.stt.aec.delay import estimate_delay
from named_pipes.stt.aec.kalman import PartitionedKalmanFilter
from named_pipes.stt.aec.reference import Reference, RingReference
from named_pipes.stt.aec.suppressor import ResidualEchoSuppressor
from named_pipes.stt.pipeline.base import SAMPLE_RATE, EchoCanceller

#: GCC-PHAT peak height (over the correlation's RMS) that counts as an echo.
_CONFIDENT = 10.0


class KalmanEchoCanceller(EchoCanceller):
    """Echo canceller: Kalman filter + residual suppressor + delay tracking.

    Args:
        model: unused (no weights); present for the registry's signature.
        reference: where the far-end signal comes from — a tool name (its
            playback ring, default ``"tts"``), a ring path, or a ready
            :class:`~named_pipes.stt.aec.reference.Reference`.
        tail_ms: length of echo path the filter models. Longer follows more
            reverberation and costs proportionally more compute.
        suppress: run the residual echo suppressor. ``False`` gives the
            linear filter's output alone (less attenuation, no spectral
            artefacts, half the delay).
        floor_db: most the suppressor attenuates a frequency bin by.
        over: suppressor aggressiveness (over-subtraction factor).
        comfort_noise: refill suppressed bins with noise at the room's level.
        headroom_ms: where the direct echo is placed inside the filter after
            a re-alignment.
        search_ms: how far a late echo is searched for (covers Bluetooth-like
            output latencies).
        align: measure the bulk delay and re-align the reference. Turn off
            only for a reference that is already sample-aligned.
    """

    block = 128

    def __init__(
        self,
        model: str | None = None,
        reference: str | Reference = "tts",
        tail_ms: float = 192.0,
        suppress: bool = True,
        floor_db: float = -30.0,
        over: float = 3.0,
        comfort_noise: bool = True,
        headroom_ms: float = 4.0,
        search_ms: float = 500.0,
        align: bool = True,
        clock=time.time,
        **_options,
    ):
        self.model = model
        m = self.block
        self.partitions = max(2, int(round(tail_ms * SAMPLE_RATE / 1000.0 / m)))
        self.tail_ms = 1000.0 * self.partitions * m / SAMPLE_RATE
        self.suppress = bool(suppress)
        self.align = bool(align)
        self._clock = clock
        if isinstance(reference, Reference):
            self.reference = reference
        else:
            self.reference = RingReference(reference, clock=clock)
        self.filter = PartitionedKalmanFilter(block=m, partitions=self.partitions)
        self.suppressor = ResidualEchoSuppressor(
            block=m,
            sample_rate=SAMPLE_RATE,
            floor_db=floor_db,
            over=over,
            comfort_noise=comfort_noise,
        )
        self.headroom = int(round(headroom_ms * SAMPLE_RATE / 1000.0))
        self.search = int(round(search_ms * SAMPLE_RATE / 1000.0))
        #: How far ahead of the microphone the reference is searched (it can
        #: only be ahead by as much as the ring has already been written).
        self.search_ahead = SAMPLE_RATE // 10
        self._window = SAMPLE_RATE  # audio used for one delay estimate
        self.delay_ms = 1000.0 * (2 * m if self.suppress else m) / SAMPLE_RATE
        self._reset_stream()

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def _reset_stream(self) -> None:
        m = self.block
        self._fed = 0  # microphone samples received
        self._done = 0  # microphone samples processed (whole blocks)
        self._in = np.zeros(0, dtype=np.float32)
        self._out = np.zeros(m, dtype=np.float32)
        self._zeros = np.zeros(m, dtype=np.float32)
        self._no_model = np.zeros(m + 1, dtype=np.float32)
        self._quiet = self.partitions + 2  # blocks since the far end was last heard
        self._mic = np.zeros(0, dtype=np.float32)
        self._lin = np.zeros(0, dtype=np.float32)
        self._opened_at = 0  # microphone sample at which the filter last (re)started
        self.rescues = 0
        self.restarts = 0
        self._far_recent = 0.0
        self._since_estimate = 0
        self._lags: list[int] = []
        self._aligned = False
        self._generation = self.reference.generation
        self.bulk_delay: int | None = None
        self.realignments = 0
        self._p_mic = 0.0
        self._p_lin = 0.0
        self._p_out = 0.0
        self.compute_s = 0.0

    def reset(self) -> None:
        self.reference.reset()
        self.filter.reset()
        self.suppressor.reset()
        self._reset_stream()

    def close(self) -> None:
        self.reference.close()

    # ------------------------------------------------------------------
    # Processing
    # ------------------------------------------------------------------

    def process(
        self, audio: np.ndarray, capture_time: float | None = None
    ) -> np.ndarray:
        t0 = time.perf_counter()
        audio = np.asarray(audio, dtype=np.float32).reshape(-1)
        n = len(audio)
        if n == 0:
            return audio
        if capture_time is None:
            capture_time = self._clock() - n / SAMPLE_RATE
        self.reference.hint(self._fed, capture_time)
        self._fed += n
        self._in = np.concatenate([self._in, audio])
        m = self.block
        blocks = len(self._in) // m
        if blocks:
            far = self.reference.fetch(self._done, blocks * m)
            if self.reference.generation != self._generation:
                self._generation = self.reference.generation
                self._realigned_elsewhere()
            produced = []
            for b in range(blocks):
                d = self._in[b * m : (b + 1) * m]
                produced.append(self._step(far[b * m : (b + 1) * m], d))
                self._done += m
                if self.align and self._track_delay() and b + 1 < blocks:
                    # Re-aligned: the rest of this call needs the new reference.
                    rest = self.reference.fetch(self._done, (blocks - b - 1) * m)
                    far[(b + 1) * m :] = rest
            self._in = self._in[blocks * m :]
            self._out = np.concatenate([self._out, *produced])
        out = self._out[:n]
        self._out = self._out[n:]
        self.compute_s += time.perf_counter() - t0
        return out

    def _step(self, x: np.ndarray, d: np.ndarray) -> np.ndarray:
        heard = bool(x.any())
        self._quiet = 0 if heard else self._quiet + 1
        self._far_recent = 0.98 * self._far_recent + (0.02 if heard else 0.0)
        if self._quiet <= self.partitions + 1:
            e, y = self.filter.step(x, d)
            model = self.filter.residual_psd
            a = 0.98
            self._p_mic = a * self._p_mic + (1 - a) * float(np.dot(d, d))
            self._p_lin = a * self._p_lin + (1 - a) * float(np.dot(e, e))
            if self._p_lin > 2.0 * self._p_mic and self._p_mic > 1e-9:
                # The filter is adding sound instead of removing it: whatever
                # it has learnt is wrong. Start over rather than wait.
                self.filter.restart()
                self._opened_at = self._done
                self._p_lin = self._p_mic
                self.restarts += 1
        else:
            # Far end silent for longer than the filter is: nothing to cancel.
            e, y, model = d, self._zeros, self._no_model
        if self.align:
            self._mic = np.concatenate([self._mic[-self._window :], d])
            self._lin = np.concatenate([self._lin[-self._window :], e])
        if not self.suppress:
            return e.astype(np.float32, copy=True)
        out = self.suppressor.step(e, y, model)
        if self._quiet <= self.partitions + 1:
            self._p_out = 0.98 * self._p_out + 0.02 * float(np.dot(out, out))
        return out

    # ------------------------------------------------------------------
    # Delay tracking
    # ------------------------------------------------------------------

    def _track_delay(self) -> bool:
        """Measure the echo's delay now and then; re-align when it has left
        the part of the filter that can model it. True if it re-aligned."""
        if self._quiet:
            return False
        self._since_estimate += 1
        period = SAMPLE_RATE // self.block // (2 if self._aligned else 4)
        if self._since_estimate < period:
            return False
        if self._far_recent < 0.5 or len(self._mic) < self._window + self.block:
            return False
        self._since_estimate = 0
        mic = self._mic[-self._window :]
        end = self._done
        lead, ahead = self.search, self.search_ahead
        far = self.reference.fetch(
            end - self._window - lead, self._window + lead + ahead, probe=True
        )
        if not far.any():
            return False
        lag, confidence = estimate_delay(mic, far, lead, lead, SAMPLE_RATE)
        if confidence < _CONFIDENT:
            self._lags.clear()
            return False
        self._lags = [*self._lags[-2:], lag]
        agreed = len(self._lags) >= 2 and abs(self._lags[-1] - self._lags[-2]) <= 3
        if not (agreed or confidence >= 2.0 * _CONFIDENT):
            return False
        self.bulk_delay = lag
        self._aligned = True
        low = self.headroom // 2
        high = self.filter.taps // 2
        if low <= lag <= high:
            self._rescue(mic, far[lead - lag : lead - lag + self._window])
            return False
        self._realign(lag - self.headroom)
        return True

    def _rescue(self, mic: np.ndarray, far: np.ndarray) -> None:
        """Re-open a filter that is not cancelling an echo that is clearly there.

        The delay estimate has just found the far end in the microphone. If
        the filter's output still holds most of it, the filter has settled on
        the wrong answer — typically "no echo", learnt while the user wore
        headphones or the loudspeaker was muted. The user's voice cannot
        cause this: it does not correlate with the far end.
        """
        if len(far) != len(mic) or len(self._lin) < len(mic):
            return
        if self._done - self._opened_at < 2 * self._window:
            return  # it has only just (re)started: give it time to converge
        before = abs(float(np.dot(mic, far)))
        after = abs(float(np.dot(self._lin[-len(mic) :], far)))
        if after > 0.5 * before:
            self.filter.soften()
            self._opened_at = self._done
            self.rescues += 1

    def _realign(self, samples: int) -> None:
        """Delay the reference by ``samples`` so the echo sits at the head of
        the filter, and carry the filter's coefficients across."""
        self.reference.shift(samples)
        if abs(samples) < self.filter.taps:
            self.filter.shift(samples)
        else:
            self.filter.reset()
        self.filter.soften()
        self._reload_far()
        self._lags.clear()
        self._opened_at = self._done
        self.bulk_delay = self.headroom
        self.realignments += 1

    def _reload_far(self) -> None:
        need = self.filter.taps + self.block
        self.filter.load_far(self.reference.fetch(self._done - need, need, probe=True))

    def _realigned_elsewhere(self) -> None:
        """The reference re-synchronised itself (ring re-created, or a stream
        skipped): the echo path estimate no longer lines up."""
        self.filter.soften()
        self._lags.clear()
        self._opened_at = self._done
        self._aligned = False

    # ------------------------------------------------------------------
    # Introspection
    # ------------------------------------------------------------------

    def stats(self) -> dict:
        def ratio_db(num: float, den: float) -> float | None:
            if num <= 1e-12 or den <= 1e-12:
                return None
            return round(10.0 * float(np.log10(num / den)), 1)

        return {
            "far_active": self._quiet == 0,
            "bulk_delay_ms": None
            if self.bulk_delay is None
            else round(1000.0 * self.bulk_delay / SAMPLE_RATE, 1),
            "realignments": self.realignments,
            "rescues": self.rescues,
            "restarts": self.restarts,
            # While the agent speaks: how much quieter the microphone got.
            "erle_db": ratio_db(self._p_mic, self._p_lin),
            "attenuation_db": ratio_db(self._p_mic, self._p_out)
            if self.suppress
            else None,
            "compute_s": round(self.compute_s, 3),
            "reference": self.reference.describe(),
        }

    def describe(self) -> dict:
        d = super().describe()
        d.update(
            tail_ms=self.tail_ms,
            suppress=self.suppress,
            reference=self.reference.describe(),
        )
        return d
