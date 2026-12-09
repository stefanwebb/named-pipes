"""
© 2025–2026, Stefan Webb. Some Rights Reserved.

Except where otherwise noted, this work is licensed under a
Creative Commons Attribution-ShareAlike 4.0 International License
https://creativecommons.org/licenses/by-sa/4.0/deed.en

A small ToolServer for clients in other languages to be tested against.

    python3 tests/tool_stub_server.py NAME [--deaf]

Prints ``ready`` once it can be connected to, and runs until it is told to
``stop``, its stdin closes, or it is killed. With ``--deaf`` it creates its
pipe but never reads it, like a server that has hung.

Commands, besides the built-in ones:

    greet    {"name": ...}  ->  {"event": "greeting", "message": "Hello, NAME!"}
    garbage                 ->  two lines that are not JSON objects, then
                                {"event": "garbage_sent"}
"""

import sys
import threading

from named_pipes.tools.server import ToolServer


def main(argv: list[str]) -> int:
    if len(argv) < 2:
        print(__doc__, file=sys.stderr)
        return 2
    name, deaf = argv[1], "--deaf" in argv[2:]

    with ToolServer(name, description="stub server for client tests") as server:

        @server.handler("greet")
        def _greet(msg, pid):
            server.reply(pid, "greeting", message=f"Hello, {msg.get('name', 'World')}!")

        @server.handler("garbage")
        def _garbage(msg, pid):
            server.send_message("this is not json", pid)
            server.send_message("[1, 2, 3]", pid)
            server.reply(pid, "garbage_sent")

        done = threading.Event() if deaf else server.listen()
        # Whoever started us ends us by closing our stdin (or by killing us).
        threading.Thread(
            target=lambda: (sys.stdin.read(), server.stop(), done.set()), daemon=True
        ).start()
        print("ready", flush=True)
        done.wait()
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
