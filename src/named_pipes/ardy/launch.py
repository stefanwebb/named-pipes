"""© 2025–2026, Stefan Webb. Some Rights Reserved.

Except where otherwise noted, this work is licensed under a
Creative Commons Attribution-ShareAlike 4.0 International License
https://creativecommons.org/licenses/by-sa/4.0/deed.en
"""

"""
Entry point for launching an ArdyServer from a serialised ArdyConfig.

Usage:
    python -m named_pipes.ardy.launch
    python -m named_pipes.ardy.launch '{"model": "nvidia/ARDY-Core-RP-20FPS-Horizon8", "device": "mps"}'
"""

import sys

from named_pipes.ardy.server import ArdyConfig, ArdyServer
from named_pipes.tools import launch


def main() -> int:
    return launch.main(ArdyServer, ArdyConfig, "ARDY", config_optional=True)


if __name__ == "__main__":
    sys.exit(main())
