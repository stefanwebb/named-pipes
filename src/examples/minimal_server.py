"""
© 2025–2026, Stefan Webb. Some Rights Reserved.

Except where otherwise noted, this work is licensed under a
Creative Commons Attribution-ShareAlike 4.0 International License
https://creativecommons.org/licenses/by-sa/4.0/deed.en

STT server: loads Voxtral Realtime via vendored voxtral, captures the default
microphone, and broadcasts transcribed tokens plus VAD speech-start /
speech-end events to all subscribers of /tmp/tool-stt.
"""

import sys

from named_pipes.stt import STTServer
from named_pipes.tools import launch


def main() -> int:
    # Listens until `stop`, Ctrl-C or SIGTERM, then removes the pipes.
    return launch.start(STTServer, "STT")


if __name__ == "__main__":
    sys.exit(main())
