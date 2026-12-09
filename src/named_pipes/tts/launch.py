"""© 2025–2026, Stefan Webb. Some Rights Reserved.

Except where otherwise noted, this work is licensed under a
Creative Commons Attribution-ShareAlike 4.0 International License
https://creativecommons.org/licenses/by-sa/4.0/deed.en
"""

"""
Entry point for launching a TTSServer from a serialised TTSConfig.

Usage:
    python -m named_pipes.tts.launch '<json>'
"""

import sys

from named_pipes.tools import launch
from named_pipes.tts.server import TTSConfig, TTSServer


def main() -> int:
    return launch.main(TTSServer, TTSConfig, "TTS", kind="tts")


if __name__ == "__main__":
    sys.exit(main())
