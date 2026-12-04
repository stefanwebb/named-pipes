"""© 2025–2026, Stefan Webb. Some Rights Reserved.

Except where otherwise noted, this work is licensed under a
Creative Commons Attribution-ShareAlike 4.0 International License
https://creativecommons.org/licenses/by-sa/4.0/deed.en

Residual echo suppressor — the non-linear stage behind the linear filter.

A linear filter cannot remove everything: small loudspeakers distort, rooms
ring for longer than the filter is, and the filter needs a moment to converge
or to follow a change. What is left is quiet but still intelligible, and a
speech recognizer will happily transcribe it. The suppressor estimates the
spectrum of that leftover and attenuates the bins it dominates, leaving the
bins where the user's voice is stronger untouched.

Leftover echo is estimated from three sources:

* the Kalman filter's own uncertainty (large before convergence and after a
  path change),
* a *leak*: the fraction of the echo estimate that gets through anyway
  (distortion, late reverberation), learnt per frequency as the average
  error-to-echo ratio over the frames in which only the echo is present,
* a decaying hold of both, for the room's tail after the far end stops.
"""

from __future__ import annotations

import numpy as np


def _smooth_bins(a: np.ndarray, width: int = 2) -> np.ndarray:
    """Moving average across neighbouring frequency bins (edges replicated)."""
    if width <= 0:
        return a
    pad = np.pad(a, width, mode="edge")
    c = np.cumsum(np.concatenate([[0.0], pad]))
    n = 2 * width + 1
    return ((c[n:] - c[:-n]) / n).astype(a.dtype, copy=False)


class ResidualEchoSuppressor:
    """Spectral post-filter. Adds one block of delay (overlap-add).

    Args:
        block: hop size; frames are ``2 * block`` long with a sqrt-Hann window.
        floor_db: most a bin is ever attenuated by.
        over: over-subtraction factor applied to the leftover-echo estimate.
        leak_db: initial leak, before one has been learnt.
        leak_min_db / leak_max_db: bounds on the learnt leak.
        leak_rise_db_s: how fast the leak gate re-opens while frames are
            rejected as holding the user's voice.
        leak_gate: a frame teaches the leak only if its error is within this
            factor of what the current leak predicts.
        tail_ms: time for the held estimate to decay by 60 dB.
        comfort_noise: refill suppressed bins with noise at the room's level.
        seed: seed of the comfort-noise generator.
    """

    def __init__(
        self,
        block: int = 128,
        sample_rate: int = 16000,
        floor_db: float = -30.0,
        over: float = 3.0,
        leak_db: float = -10.0,
        leak_min_db: float = -35.0,
        leak_max_db: float = 0.0,
        leak_rise_db_s: float = 1.5,
        leak_gate: float = 4.0,
        tail_ms: float = 400.0,
        comfort_noise: bool = True,
        seed: int = 0,
    ):
        self.block = int(block)
        self.bins = self.block + 1
        self.floor = 10.0 ** (floor_db / 20.0)
        self.over = float(over)
        self.leak0 = 10.0 ** (leak_db / 10.0)
        self.leak_min = 10.0 ** (leak_min_db / 10.0)
        self.leak_max = 10.0 ** (leak_max_db / 10.0)
        blocks_per_s = sample_rate / self.block
        self.rise = 10.0 ** (leak_rise_db_s / blocks_per_s / 10.0)
        self.decay = 10.0 ** (-6.0 / (tail_ms / 1000.0 * blocks_per_s))
        self.leak_smooth = float(np.exp(-1.0 / (1.0 * blocks_per_s)))
        self.leak_gate = float(leak_gate)
        self.leak_warmup = int(0.25 * blocks_per_s)
        self.noise_rise = 10.0 ** (3.0 / blocks_per_s / 10.0)
        self.comfort_noise = bool(comfort_noise)
        self.seed = seed
        self.window = np.sqrt(np.hanning(2 * self.block + 1)[:-1]).astype(np.float32)
        self.reset()

    def reset(self) -> None:
        m, k = self.block, self.bins
        self._e = np.zeros(2 * m, dtype=np.float32)
        self._y = np.zeros(2 * m, dtype=np.float32)
        self._ola = np.zeros(m, dtype=np.float32)
        self._se = np.zeros(k, dtype=np.float32)
        self._sy = np.zeros(k, dtype=np.float32)
        self._hold = np.zeros(k, dtype=np.float32)
        self._model_prev = np.zeros(k, dtype=np.float32)
        self._sn = np.zeros(k, dtype=np.float32)
        self._le = np.zeros(k, dtype=np.float32)
        self._ly = np.zeros(k, dtype=np.float32)
        self.noise = np.zeros(k, dtype=np.float32)
        self._noise_init = False
        self._noise_frames = 0
        self._rng = np.random.default_rng(self.seed)
        self.leak = np.full(k, self.leak0, dtype=np.float32)
        self._leak_wide = self.leak0
        self._leak_frames = 0
        #: Mean gain applied to the last frame (1.0 = untouched).
        self.gain = 1.0

    def reset_leak(self) -> None:
        self.leak[:] = self.leak0
        self._leak_wide = self.leak0
        self._leak_frames = 0
        self._le[:] = 0.0
        self._ly[:] = 0.0

    def step(self, e: np.ndarray, y: np.ndarray, model_psd: np.ndarray) -> np.ndarray:
        """Process one block of filter output.

        ``e`` is the linear filter's output, ``y`` its echo estimate and
        ``model_psd`` the filter's predicted leftover-echo spectrum. Returns
        the block that entered one call earlier.
        """
        m = self.block
        self._e[:m] = self._e[m:]
        self._e[m:] = e
        self._y[:m] = self._y[m:]
        self._y[m:] = y
        Y = np.fft.rfft(self._y * self.window)
        py = (Y.real**2 + Y.imag**2).astype(np.float32)
        model = 0.5 * (model_psd + self._model_prev)
        self._model_prev = model_psd.astype(np.float32, copy=True)
        if not (py.any() or self._hold.any() or model.any()):
            # No far-end energy anywhere: pass the block through untouched.
            E = np.fft.rfft(self._e * self.window)
            self._track_noise((E.real**2 + E.imag**2).astype(np.float32))
            out = self._ola + self._e[:m] * self.window[:m] ** 2
            self._ola = self._e[m:] * self.window[m:] ** 2
            self.gain = 1.0
            return out
        E = np.fft.rfft(self._e * self.window)
        pe = (E.real**2 + E.imag**2).astype(np.float32)
        self._se = 0.7 * self._se + 0.3 * pe
        self._sy = 0.7 * self._sy + 0.3 * py
        self._track_noise(pe)
        self._learn_leak(pe, py)
        leftover = self.leak * np.maximum(py, self._sy) + model
        self._hold = np.maximum(leftover, self.decay * self._hold)
        self._hold[self._hold < 1e-14] = 0.0
        # Against the larger of the smoothed and the current spectrum: steady
        # enough not to chirp, quick enough to open for the user's first word.
        den = np.maximum(_smooth_bins(pe, 1), self._se)
        g = 1.0 - self.over * self._hold / (den + 1e-12)
        g = _smooth_bins(np.clip(g, self.floor, 1.0).astype(np.float32), 1)
        self.gain = float(g.mean())
        out_spec = g * E
        if self.comfort_noise:
            # Refill what was removed with noise at the room's own level, so
            # the output does not drop to an unnatural silence between words.
            amp = np.sqrt(0.5 * self.noise * np.maximum(1.0 - g * g, 0.0))
            out_spec = out_spec + amp * (
                self._rng.standard_normal(self.bins)
                + 1j * self._rng.standard_normal(self.bins)
            )
        frame = np.fft.irfft(out_spec, n=2 * m).astype(np.float32) * self.window
        out = self._ola + frame[:m]
        self._ola = frame[m:]
        return out

    def _learn_leak(self, pe: np.ndarray, py: np.ndarray) -> None:
        """Average the error-to-echo ratio over frames that hold only echo.

        Whether a frame is "only echo" is judged across the whole band: the
        error is then no stronger than the current leak predicts (within
        ``leak_gate``). The user's voice breaks that at once, so those frames
        are left out and the leak does not learn to suppress the user. While
        frames are being rejected the gate opens slowly, so a leak that has
        really grown (the volume went up and the loudspeaker distorts) is
        found again.
        """
        echo = float(py.sum())
        if echo <= 1e-9 * self.bins:
            return
        excess = np.maximum(pe - self.noise, 0.0)
        if float(excess.sum()) > self.leak_gate * self._leak_wide * echo:
            self._leak_wide = min(self._leak_wide * self.rise, self.leak_max)
            return
        ls = self.leak_smooth
        self._le = ls * self._le + (1.0 - ls) * excess
        self._ly = ls * self._ly + (1.0 - ls) * py
        self._leak_frames += 1
        if self._leak_frames < self.leak_warmup:
            return
        wide = float(self._le.sum()) / (float(self._ly.sum()) + 1e-12)
        self._leak_wide = float(np.clip(wide, self.leak_min, self.leak_max))
        ratio = _smooth_bins(self._le) / (_smooth_bins(self._ly) + 1e-12)
        # A bin with almost no echo estimate says nothing about its own leak.
        known = self._ly > 1e-3 * float(self._ly.mean())
        self.leak = np.where(known, ratio, self._leak_wide).astype(np.float32)
        np.clip(self.leak, self.leak_min, self.leak_max, out=self.leak)

    def _track_noise(self, pe: np.ndarray) -> None:
        """Minimum-statistics noise floor: follows dips at once, rises slowly."""
        self._sn = 0.9 * self._sn + 0.1 * pe
        if not self._noise_init:
            self._noise_frames += 1
            self.noise = (
                np.maximum(self.noise, self._sn)
                if self._noise_frames > 1
                else self._sn.copy()
            )
            self._noise_init = self._noise_frames >= 10
            return
        self.noise = np.minimum(self._sn, self.noise * self.noise_rise)
