"""© 2025–2026, Stefan Webb. Some Rights Reserved.

Except where otherwise noted, this work is licensed under a
Creative Commons Attribution-ShareAlike 4.0 International License
https://creativecommons.org/licenses/by-sa/4.0/deed.en

Position-based band-limited resampling.

Echo cancellation needs the loudspeaker signal at the microphone's rate, read
at an arbitrary, moving offset into a ring that another process writes. A
stateful stream resampler does not fit: re-reading the same stretch must give
the same samples. :class:`SincInterpolator` instead evaluates the signal at
explicit fractional positions with a windowed-sinc kernel, so any output
sample can be computed on its own. The kernel low-passes at the lower of the
two Nyquist frequencies, which the echo canceller needs: content the
microphone's converter filtered out must not be in the reference either.
"""

from __future__ import annotations

import numpy as np

#: Sub-sample positions the kernel is tabulated at. 512 makes the common
#: ratios (48k, 24k, 16k → 16k) exact.
PHASES = 512


class SincInterpolator:
    """Evaluates a signal sampled at ``sr_in`` at positions on an ``sr_out`` grid.

    Args:
        sr_in: rate of the signal being read.
        sr_out: rate of the grid it is read on (sets the low-pass cut-off).
        zero_crossings: kernel half-width, in zero crossings of the sinc.
    """

    def __init__(self, sr_in: int, sr_out: int, zero_crossings: int = 16):
        self.sr_in = int(sr_in)
        self.sr_out = int(sr_out)
        self.ratio = self.sr_in / self.sr_out
        cutoff = min(1.0, self.sr_out / self.sr_in) * 0.94
        self.half = int(np.ceil(zero_crossings / cutoff))
        offsets = np.arange(-self.half + 1, self.half + 1, dtype=np.float64)
        phase = np.arange(PHASES, dtype=np.float64)[:, None] / PHASES
        t = offsets[None, :] - phase
        window = np.i0(8.6 * np.sqrt(np.clip(1.0 - (t / self.half) ** 2, 0.0, 1.0)))
        bank = cutoff * np.sinc(cutoff * t) * window
        bank /= bank.sum(axis=1, keepdims=True)
        self.bank = bank.astype(np.float32)
        self.identity = self.sr_in == self.sr_out

    def span(self, first: float, n: int) -> tuple[int, int]:
        """Input sample range ``[lo, hi)`` needed for ``n`` outputs from ``first``."""
        last = first + (n - 1) * self.ratio
        return int(np.floor(first)) - self.half + 1, int(np.floor(last)) + self.half + 1

    def __call__(self, signal: np.ndarray, origin: int, first: float, n: int):
        """Evaluate ``n`` samples at positions ``first + i * ratio``.

        ``signal[j]`` is input sample ``origin + j`` and must cover
        :meth:`span`.
        """
        pos = first + np.arange(n, dtype=np.float64) * self.ratio
        base = np.floor(pos)
        ph = np.rint((pos - base) * PHASES).astype(np.int64)
        base = base.astype(np.int64)
        carry = ph == PHASES
        base[carry] += 1
        ph[carry] = 0
        taps = 2 * self.half
        windows = np.lib.stride_tricks.sliding_window_view(signal, taps)
        rows = base - origin - self.half + 1
        return np.einsum("ij,ij->i", windows[rows], self.bank[ph], dtype=np.float32)
