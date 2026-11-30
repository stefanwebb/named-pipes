"""© 2025–2026, Stefan Webb. Some Rights Reserved.

Except where otherwise noted, this work is licensed under a
Creative Commons Attribution-ShareAlike 4.0 International License
https://creativecommons.org/licenses/by-sa/4.0/deed.en

Audio file helpers for offline pipeline runs.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from named_pipes.stt.pipeline.base import SAMPLE_RATE, as_mono_f32, resample


def load_audio(path_or_audio, sample_rate: int | None = None) -> np.ndarray:
    """Return 16 kHz mono float32 audio from a path or an array.

    Arrays are assumed to be at ``sample_rate`` (default 16 kHz).
    """
    if isinstance(path_or_audio, (str, Path)):
        import soundfile as sf

        data, sr = sf.read(str(path_or_audio), dtype="float32", always_2d=True)
        audio = data.mean(axis=1)
    else:
        audio = as_mono_f32(path_or_audio)
        sr = sample_rate or SAMPLE_RATE
    return resample(audio, sr, SAMPLE_RATE)


def mix_at_snr(speech: np.ndarray, noise: np.ndarray, snr_db: float) -> np.ndarray:
    """Mix ``noise`` (looped/trimmed) into ``speech`` at the given SNR."""
    if len(noise) < len(speech):
        noise = np.tile(noise, int(np.ceil(len(speech) / max(len(noise), 1))))
    noise = noise[: len(speech)]
    ps = float(np.mean(speech**2)) + 1e-12
    pn = float(np.mean(noise**2)) + 1e-12
    gain = np.sqrt(ps / (pn * 10 ** (snr_db / 10)))
    return (speech + gain * noise).astype(np.float32)
