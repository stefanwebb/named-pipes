"""© 2025–2026, Stefan Webb. Some Rights Reserved.

Except where otherwise noted, this work is licensed under a
Creative Commons Attribution-ShareAlike 4.0 International License
https://creativecommons.org/licenses/by-sa/4.0/deed.en
"""

"""
Entry point for launching an STTServer from a serialised STTConfig.

Usage:
    python -m named_pipes.stt.launch '<json>'
"""

import sys

from named_pipes.stt.server import STTConfig, STTServer
from named_pipes.tools import launch


def main() -> int:
    return launch.main(STTServer, STTConfig, "STT", kind="stt")


if __name__ == "__main__":
    sys.exit(main())
