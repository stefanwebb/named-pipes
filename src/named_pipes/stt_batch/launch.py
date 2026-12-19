"""© 2025–2026, Stefan Webb. Some Rights Reserved.

Except where otherwise noted, this work is licensed under a
Creative Commons Attribution-ShareAlike 4.0 International License
https://creativecommons.org/licenses/by-sa/4.0/deed.en
"""

"""
Entry point for launching an STTBatchServer from a serialised STTBatchConfig.

Usage:
    python -m named_pipes.stt_batch.launch '<json>'
"""

import sys

from named_pipes.stt_batch.server import STTBatchConfig, STTBatchServer
from named_pipes.tools import launch


def main() -> int:
    return launch.main(STTBatchServer, STTBatchConfig, "STT-BATCH", kind="stt-batch")


if __name__ == "__main__":
    sys.exit(main())
