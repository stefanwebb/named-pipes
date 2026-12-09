"""
© 2025–2026, Stefan Webb. Some Rights Reserved.

Except where otherwise noted, this work is licensed under a
Creative Commons Attribution-ShareAlike 4.0 International License
https://creativecommons.org/licenses/by-sa/4.0/deed.en

ToolClient — implements the client side of the Named Pipe Tools protocol.

See named-pipe-tools.md for the full specification.
"""

import itertools
import json
import logging
import threading
from collections.abc import Callable

from named_pipes.errors import ServerNotRespondingError
from named_pipes.paths import tool_pipe_path
from named_pipes.pipes.text import Role, TextNamedPipe

log = logging.getLogger(__name__)

#: An event handler: ``fn(msg)``.
EventHandler = Callable[[dict], None]


class ToolClient(TextNamedPipe):
    """Named-pipe client that follows the Named Pipe Tools protocol.

    Connects to the ``ToolServer`` named *name*; raises
    ``ServerNotFoundError`` if there is none.

    The context manager starts the listener, subscribes on entry, and
    unsubscribes on exit::

        with ToolClient("chat") as client:
            client.send_command("ping")

    Without the context manager, call ``listen()`` then ``subscribe()``
    manually, and ``unsubscribe()`` / ``close()`` before discarding.

    Register event handlers with the ``on`` decorator, or ``on_any`` for
    every event::

        @client.on("reply")
        def _(msg):
            print(msg.get("text"))

    :meth:`request` sends a command and waits for its answer.
    """

    #: Seconds the context manager waits for the server to confirm the
    #: subscription before giving up with ``ServerNotRespondingError``. A pipe
    #: left behind by a crashed server exists but never answers.
    SUBSCRIBE_TIMEOUT_S: float | None = 10.0

    def __init__(self, name: str, *, pipe_path: str | None = None):
        """Connect to the server named *name*, or to the one at *pipe_path*."""
        super().__init__(pipe_path or tool_pipe_path(name), Role.CLIENT)
        self._tool_name = name
        self._subscribed = threading.Event()
        self._handlers: dict[str, EventHandler] = {}
        self._any_handlers: list[EventHandler] = []
        self._request_ids = itertools.count(1)
        self._request_waiters: dict[str, tuple[threading.Event, list[dict]]] = {}
        self._request_waiters_lock = threading.Lock()

    # --- decorators for event handlers ---

    def on(self, event: str):
        """Decorator that registers the handler for *event*, replacing any other.

        The registered function must accept ``(msg: dict)``.
        """

        def decorator(fn: EventHandler) -> EventHandler:
            self._handlers[event] = fn
            return fn

        return decorator

    def on_any(self, fn: EventHandler) -> EventHandler:
        """Register *fn* for every event, after the event's own handler.

        Any number can be registered. ``subscribed`` is not passed on.
        """
        self._any_handlers.append(fn)
        return fn

    # --- sending helpers ---

    def send_command(self, cmd: str, **kwargs):
        """Send ``{"pid": ..., "cmd": cmd, ...kwargs}`` to the server."""
        payload = {"pid": self._pid, "cmd": cmd}
        payload.update(kwargs)
        self.send_message(json.dumps(payload))

    def request(self, cmd: str, timeout: float | None = 5.0, **kwargs) -> dict | None:
        """Send *cmd* and return the event that answers it.

        The command carries a ``req_id``, which the server echoes in its
        answer; broadcasts that arrive in between are left to the handlers.
        Returns ``None`` if nothing answers within *timeout* seconds. A
        command that fails is answered with an ``error`` event, so check
        ``reply["event"]``. Needs :meth:`listen` to be running; do not call
        it from an event handler, which runs on the listener thread.
        """
        req_id = f"{self._pid}-{next(self._request_ids)}"
        waiter: tuple[threading.Event, list[dict]] = (threading.Event(), [])
        with self._request_waiters_lock:
            self._request_waiters[req_id] = waiter
        try:
            self.send_command(cmd, req_id=req_id, **kwargs)
            if not waiter[0].wait(timeout):
                return None
            return waiter[1][0]
        finally:
            with self._request_waiters_lock:
                self._request_waiters.pop(req_id, None)

    def subscribe(self, timeout: float | None = None) -> bool:  # type: ignore[override]
        """Send ``subscribe`` and block until the server confirms.

        (A client's ``subscribe`` asks; a server's, on the base class, grants.)

        With *timeout* (seconds), give up after that long and return ``False``:
        a pipe left behind by a crashed server exists but never answers.
        """
        self.send_command("subscribe")
        return self._subscribed.wait(timeout)

    def unsubscribe(self):  # type: ignore[override]
        """Send ``unsubscribe`` (no response expected)."""
        self.send_command("unsubscribe")

    # --- message handler ---

    def msg_handler_fn(self, msg: dict, _pid: int | None):
        event = msg.get("event")
        if event == "subscribed":
            self._subscribed.set()
            return
        req_id = msg.get("req_id")
        if isinstance(req_id, str):
            with self._request_waiters_lock:
                waiter = self._request_waiters.get(req_id)
            if waiter is not None and not waiter[0].is_set():
                waiter[1].append(msg)
                waiter[0].set()
        fn = self._handlers.get(event) if isinstance(event, str) else None
        if fn:
            fn(msg)
        for any_fn in list(self._any_handlers):
            any_fn(msg)

    # --- context manager ---

    def __enter__(self):
        self.listen()
        try:
            subscribed = self.subscribe(self.SUBSCRIBE_TIMEOUT_S)
        except BaseException:
            self.close()
            raise
        if not subscribed:
            self.close()
            raise ServerNotRespondingError(
                f"server '{self._tool_name}' did not confirm the subscription "
                f"within {self.SUBSCRIBE_TIMEOUT_S:g} s"
            )
        return self

    def __exit__(self, *_):
        try:
            self.unsubscribe()
        except OSError:
            pass  # the server is gone or has stopped reading; nothing to undo
        self._close()
