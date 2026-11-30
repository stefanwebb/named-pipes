"""© 2025–2026, Stefan Webb. Some Rights Reserved.

Except where otherwise noted, this work is licensed under a
Creative Commons Attribution-ShareAlike 4.0 International License
https://creativecommons.org/licenses/by-sa/4.0/deed.en

Backwards-compatible home of ``ForcedAligner`` (the mlx-audio Qwen3 forced
aligner). The implementation lives in :mod:`named_pipes.stt.align.qwen3`;
build aligners through the registry (``kind="aligner"``) in new code.
"""

from named_pipes.stt.align.qwen3 import DEFAULT_MODEL as DEFAULT_ALIGN_MODEL
from named_pipes.stt.align.qwen3 import ForcedAligner, Qwen3Aligner

__all__ = ["DEFAULT_ALIGN_MODEL", "ForcedAligner", "Qwen3Aligner"]
