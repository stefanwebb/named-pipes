"""
© 2025–2026, Stefan Webb. Some Rights Reserved.

Except where otherwise noted, this work is licensed under a
Creative Commons Attribution-ShareAlike 4.0 International License
https://creativecommons.org/licenses/by-sa/4.0/deed.en

TTS backends. Each backend imports its heavy dependencies only in
``load()``, so this package imports on any platform.
"""

from named_pipes.tts.backends.base import (
    AudioChunk,
    SynthesisRequest,
    TTSBackend,
    VoiceInfo,
)
from named_pipes.tts.catalog import (
    MLX_AUDIO,
    POCKET_TTS,
    SINE,
    VLLM_OMNI,
    ModelProfile,
)


def create_backend(
    profile: ModelProfile, *, options: dict | None = None, isolate: bool = False
) -> TTSBackend:
    """Return an (unloaded) backend for *profile*."""
    if isolate:
        from named_pipes.tts.backends.subprocess import SubprocessBackend

        return SubprocessBackend(profile, options)
    if profile.backend == MLX_AUDIO:
        from named_pipes.tts.backends.mlx_audio import MlxAudioBackend

        return MlxAudioBackend(profile, options)
    if profile.backend == POCKET_TTS:
        from named_pipes.tts.backends.pocket import PocketTTSBackend

        return PocketTTSBackend(profile, options)
    if profile.backend == VLLM_OMNI:
        from named_pipes.tts.backends.vllm_omni import VllmOmniBackend

        return VllmOmniBackend(profile, options)
    if profile.backend == SINE:
        from named_pipes.tts.backends.sine import SineBackend

        return SineBackend(profile, options)
    raise ValueError(f"unknown TTS backend {profile.backend!r}")


__all__ = [
    "AudioChunk",
    "SynthesisRequest",
    "TTSBackend",
    "VoiceInfo",
    "create_backend",
]
