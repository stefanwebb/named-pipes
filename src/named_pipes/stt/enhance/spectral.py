"""© 2025–2026, Stefan Webb. Some Rights Reserved.

Except where otherwise noted, this work is licensed under a
Creative Commons Attribution-ShareAlike 4.0 International License
https://creativecommons.org/licenses/by-sa/4.0/deed.en

Streaming spectral-gate denoiser — a dependency-free baseline.

Classic STFT noise gate: a per-bin noise estimate (minimum-tracking) and a
smoothed Wiener-style gain, overlap-added with a 512-sample sqrt-Hann window
and 256-sample hop (16 ms hop, 32 ms total delay). Good enough to show
whether a denoised VAD path helps on your audio before trying a neural model.
"""

from __future__ import annotations

import numpy as np

from named_pipes.stt.pipeline.base import BufferedEnhancer, Denoiser


class SpectralGateDenoiser(BufferedEnhancer, Denoiser):
    block_samples = 256

    def __init__(
        self,
        model: str | None = None,
        strength: float = 1.0,
        floor: float = 0.1,
        **_options,
    ):
        self.model = model
        self.n_fft = 512
        self.hop = self.block_samples
        self.strength = strength
        self.gain_floor = floor
        self.bias = 2.5
        self.window = np.sqrt(np.hanning(self.n_fft + 1)[:-1]).astype(np.float32)
        # OLA lag (n_fft - hop) plus BufferedEnhancer's one-block pad.
        self.delay_ms = 1000.0 * (self.n_fft - self.hop + self.block_samples) / 16000
        super().__init__()
        self._reset_dsp()

    def _reset_dsp(self) -> None:
        self._frame = np.zeros(self.n_fft, dtype=np.float32)
        self._ola = np.zeros(self.n_fft, dtype=np.float32)
        self._noise = None
        self._smooth = None
        self._gain = np.ones(self.n_fft // 2 + 1, dtype=np.float32)

    def reset(self) -> None:
        super().reset()
        self._reset_dsp()

    def process_block(self, block: np.ndarray) -> np.ndarray:
        self._frame = np.concatenate([self._frame[self.hop :], block])
        spec = np.fft.rfft(self._frame * self.window)
        power = (np.abs(spec) ** 2).astype(np.float32)
        # Smooth power over time, then track its minimum. The minimum of a
        # smoothed periodogram underestimates the noise mean, so scale it by a
        # bias factor before computing the a-posteriori SNR.
        if self._smooth is None:
            self._smooth = power.copy()
            self._noise = power.copy()
        self._smooth = 0.7 * self._smooth + 0.3 * power
        self._noise = np.where(
            self._smooth < self._noise,
            self._smooth,
            1.003 * self._noise,
        )
        noise = self._noise * self.bias * self.strength
        snr = np.maximum(self._smooth / (noise + 1e-10) - 1.0, 0.0)
        gain = np.maximum(snr / (snr + 1.0), self.gain_floor).astype(np.float32)
        self._gain = 0.6 * self._gain + 0.4 * gain
        spec = spec * self._gain
        out = np.fft.irfft(spec, n=self.n_fft).astype(np.float32)
        self._ola += out * self.window
        result = self._ola[: self.hop].copy()
        self._ola = np.concatenate(
            [self._ola[self.hop :], np.zeros(self.hop, np.float32)]
        )
        return result
