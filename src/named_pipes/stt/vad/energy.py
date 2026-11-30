"""© 2025–2026, Stefan Webb. Some Rights Reserved.

Except where otherwise noted, this work is licensed under a
Creative Commons Attribution-ShareAlike 4.0 International License
https://creativecommons.org/licenses/by-sa/4.0/deed.en

Adaptive energy VAD — a dependency-free baseline.

Tracks a noise floor with a slow attack / fast release and maps the frame's
level above that floor to a pseudo-probability. Useful for tests and as a
lower bound in A/B runs; it has no notion of what speech sounds like, so music
and noise bursts trigger it.
"""

from __future__ import annotations

import numpy as np

from named_pipes.stt.pipeline.base import VAD


class EnergyVAD(VAD):
    def __init__(
        self,
        model: str | None = None,
        frame_ms: int = 20,
        margin_db: float = 9.0,
        floor_db: float = -65.0,
        **_options,
    ):
        self.model = model
        self.frame_samples = int(16 * frame_ms)
        self.margin_db = margin_db
        self.floor_init = floor_db
        self.reset()

    def reset(self) -> None:
        self._floor = self.floor_init

    def __call__(self, frame: np.ndarray) -> float:
        rms = float(np.sqrt(np.mean(np.square(frame)) + 1e-12))
        db = 20.0 * np.log10(rms + 1e-12)
        # Noise floor follows quiet frames quickly and loud frames slowly.
        if db < self._floor:
            self._floor = 0.7 * self._floor + 0.3 * db
        else:
            self._floor = 0.995 * self._floor + 0.005 * db
        # Never treat anything quieter than floor_db as the noise floor, so
        # digital silence (or an enhancer's startup delay) does not make the
        # first real noise look like speech.
        self._floor = max(self._floor, self.floor_init)
        excess = db - (self._floor + self.margin_db)
        return float(1.0 / (1.0 + np.exp(-excess / 2.0)))
