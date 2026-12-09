"""© 2025–2026, Stefan Webb. Some Rights Reserved.

Except where otherwise noted, this work is licensed under a
Creative Commons Attribution-ShareAlike 4.0 International License
https://creativecommons.org/licenses/by-sa/4.0/deed.en
"""

"""
Entry point for launching a ChatServer from a serialised ChatConfig.

Usage:
    python -m named_pipes.chat.launch '<json>'
"""

import sys

from named_pipes.chat.server import ChatConfig, ChatServer
from named_pipes.tools import launch


def main() -> int:
    return launch.main(ChatServer, ChatConfig, "Chat", kind="chat")


if __name__ == "__main__":
    sys.exit(main())
