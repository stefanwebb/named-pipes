"""© 2025–2026, Stefan Webb. Some Rights Reserved.

Except where otherwise noted, this work is licensed under a
Creative Commons Attribution-ShareAlike 4.0 International License
https://creativecommons.org/licenses/by-sa/4.0/deed.en
"""

"""
Entry point for launching an AMTServer from a serialised AMTConfig.

Usage:
    python -m named_pipes.amt.launch '<json>'
"""

import sys

from named_pipes.amt.server import AMTConfig, AMTServer
from named_pipes.tools import launch


def main() -> int:
    return launch.main(AMTServer, AMTConfig, "AMT", kind="amt")


if __name__ == "__main__":
    sys.exit(main())
