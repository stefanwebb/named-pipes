"""© 2025–2026, Stefan Webb. Some Rights Reserved.

Except where otherwise noted, this work is licensed under a
Creative Commons Attribution-ShareAlike 4.0 International License
https://creativecommons.org/licenses/by-sa/4.0/deed.en
"""

"""
Entry point for launching a MotionStubServer from a serialised MotionStubConfig.

Usage:
    python -m named_pipes.motion.launch
    python -m named_pipes.motion.launch '{"text": false, "max_context_poses": 4}'
"""

import sys

from named_pipes.motion.stub import MotionStubConfig, MotionStubServer
from named_pipes.tools import launch


def main() -> int:
    return launch.main(
        MotionStubServer, MotionStubConfig, "Motion", config_optional=True
    )


if __name__ == "__main__":
    sys.exit(main())
