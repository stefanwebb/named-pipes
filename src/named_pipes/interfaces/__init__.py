"""© 2025–2026, Stefan Webb. Some Rights Reserved.

Except where otherwise noted, this work is licensed under a
Creative Commons Attribution-ShareAlike 4.0 International License
https://creativecommons.org/licenses/by-sa/4.0/deed.en
"""

from named_pipes.interfaces.amt import AMT
from named_pipes.interfaces.ardy import ARDY
from named_pipes.interfaces.base import BASE
from named_pipes.interfaces.chat import CHAT
from named_pipes.interfaces.interface import (
    NO_REPLY,
    ArgSpec,
    CommandSpec,
    EventSpec,
    Interface,
)
from named_pipes.interfaces.jobs import JOBS
from named_pipes.interfaces.models import MODELS
from named_pipes.interfaces.motion import MOTION
from named_pipes.interfaces.playback import PLAYBACK
from named_pipes.interfaces.stt import STT
from named_pipes.interfaces.stt_batch import STT_BATCH
from named_pipes.interfaces.tts import TTS

__all__ = [
    "AMT",
    "ARDY",
    "BASE",
    "CHAT",
    "JOBS",
    "MODELS",
    "MOTION",
    "NO_REPLY",
    "PLAYBACK",
    "STT",
    "STT_BATCH",
    "TTS",
    "ArgSpec",
    "CommandSpec",
    "EventSpec",
    "Interface",
]
