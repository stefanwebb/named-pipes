"""© 2025–2026, Stefan Webb. Some Rights Reserved.

Except where otherwise noted, this work is licensed under a
Creative Commons Attribution-ShareAlike 4.0 International License
https://creativecommons.org/licenses/by-sa/4.0/deed.en
"""

"""Realtime voice pipeline: isolator → denoiser → VAD → streaming ASR → end-of-turn.

Lightweight to import; components load lazily through the registry.
"""

from named_pipes.stt.pipeline.base import (
    SAMPLE_RATE,
    VAD,
    ASRUpdate,
    Denoiser,
    Enhancer,
    Isolator,
    StreamingASR,
    TurnDetector,
)
from named_pipes.stt.pipeline.engine import (
    PipelineConfig,
    PipelineListener,
    VoicePipeline,
)
from named_pipes.stt.pipeline.registry import build, catalogue, names

__all__ = [
    "SAMPLE_RATE",
    "VAD",
    "ASRUpdate",
    "Denoiser",
    "Enhancer",
    "Isolator",
    "PipelineConfig",
    "PipelineListener",
    "StreamingASR",
    "TurnDetector",
    "VoicePipeline",
    "build",
    "catalogue",
    "names",
]
