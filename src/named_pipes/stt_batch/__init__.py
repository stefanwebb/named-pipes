"""© 2025–2026, Stefan Webb. Some Rights Reserved.

Except where otherwise noted, this work is licensed under a
Creative Commons Attribution-ShareAlike 4.0 International License
https://creativecommons.org/licenses/by-sa/4.0/deed.en
"""

"""Speech-to-text for audio and video files over a named pipe."""

from named_pipes.stt_batch.server import STTBatchConfig, STTBatchServer, STTBatchState

__all__ = ["STTBatchConfig", "STTBatchServer", "STTBatchState"]
