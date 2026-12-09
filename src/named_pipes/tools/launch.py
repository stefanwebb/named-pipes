"""
© 2025–2026, Stefan Webb. Some Rights Reserved.

Except where otherwise noted, this work is licensed under a
Creative Commons Attribution-ShareAlike 4.0 International License
https://creativecommons.org/licenses/by-sa/4.0/deed.en

Running a server as a process: the part every ``launch.py`` and
``cpipe --serve`` have in common.

    python -m named_pipes.chat.launch '<config json>'

This is where the library's exceptions become an exit status and where
SIGTERM becomes a clean stop, so that a server told to end removes its pipes.
"""

import signal
import sys
import threading
from collections.abc import Callable
from typing import Any

from pydantic import BaseModel, ValidationError

from named_pipes.errors import NamedPipesError
from named_pipes.logs import enable_console_logging
from named_pipes.tools.server import ToolServer
from named_pipes.utils import install_hint


def serve(server: ToolServer, label: str) -> int:
    """Listen until *server* stops, then close it; return the exit status.

    0 after ``stop``, Ctrl-C or SIGTERM; 1 if the server stopped because its
    model could not be loaded (the server has already said why).
    """
    in_main_thread = threading.current_thread() is threading.main_thread()
    previous = None
    with server:
        if in_main_thread:
            # Ends listen() like a `stop` command, so the with-block removes
            # the pipes; the default action would kill us and leave them.
            previous = signal.signal(signal.SIGTERM, lambda *_: server.stop())
        try:
            done = server.listen()
            if not done.is_set():  # already stopped: it is not listening
                print(
                    f"{label} server '{server.name}' listening on {server.pipe_path}",
                    flush=True,
                )
            done.wait()
        except KeyboardInterrupt:
            print(f"\n{label} server shutting down.", flush=True)
            return 0
        finally:
            if in_main_thread and previous is not None:
                signal.signal(signal.SIGTERM, previous)
        return 1 if getattr(server, "load_error", None) else 0


def start(make_server: Callable[[], ToolServer], label: str) -> int:
    """Create a server with ``make_server()`` and :func:`serve` it.

    Errors a user can act on (a second server of the same name, an invalid
    config) are printed, not raised. A missing optional package is raised as
    ``ModuleNotFoundError`` for the caller to turn into an install hint.
    """
    enable_console_logging()
    try:
        server = make_server()
    except (NamedPipesError, ValidationError) as exc:
        print(f"{label}: {exc}", file=sys.stderr)
        return 1
    return serve(server, label)


def main(
    server_cls: Callable[[Any], ToolServer],
    config_cls: type[BaseModel],
    label: str,
    *,
    kind: str | None = None,
    argv: list[str] | None = None,
    config_optional: bool = False,
) -> int:
    """Entry point of a ``launch`` module: config JSON in ``argv[1]``."""
    argv = sys.argv if argv is None else argv
    if len(argv) < 2 and not config_optional:
        module = server_cls.__module__.rsplit(".", 1)[0]
        print(f"usage: python -m {module}.launch '<config json>'", file=sys.stderr)
        return 1
    try:
        config = (
            config_cls.model_validate_json(argv[1]) if len(argv) > 1 else config_cls()
        )
    except ValidationError as exc:
        print(f"{label}: invalid config: {exc}", file=sys.stderr)
        return 1
    try:
        return start(lambda: server_cls(config), label)
    except ModuleNotFoundError as exc:
        # A server's packages are optional extras; say which one is missing.
        hint = install_hint(exc, kind) if kind else None
        if hint is None:
            raise
        print(f"{label}: {hint}", file=sys.stderr)
        return 1
