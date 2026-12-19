"""
© 2025–2026, Stefan Webb. Some Rights Reserved.

Except where otherwise noted, this work is licensed under a
Creative Commons Attribution-ShareAlike 4.0 International License
https://creativecommons.org/licenses/by-sa/4.0/deed.en

ToolServer — implements the Named Pipe Tools protocol (server side).

See named-pipe-tools.md for the full specification.
"""

import inspect
import json
import logging
import os
import threading
from collections.abc import Callable
from enum import Enum
from pathlib import Path

from named_pipes.paths import TOOL_PREFIX, tool_pipe_path, validate_tool_name
from named_pipes.pipes.text import Role, TextNamedPipe
from named_pipes.registry import INTERFACES
from named_pipes.utils import acquire_server_lock, remove_stale_locks, scan_pipes

log = logging.getLogger(__name__)

#: A command handler: ``fn(msg, pid)``. *pid* is the sender, or ``None`` when
#: the message did not carry a usable one.
Handler = Callable[[dict, "int | None"], None]


class ToolState(Enum):
    RUNNING = "running"
    STOPPING = "stopping"


def _sender_pid(value) -> int | None:
    """The sender's pid from a message, or ``None`` if it is not a pid.

    The value is used in a file name and as a table key, and it comes off the
    wire, so only a positive integer will do.
    """
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        return None
    return value


class ToolServer(TextNamedPipe):
    """Named-pipe server that follows the Named Pipe Tools protocol.

    Listens on ``tool-{name}`` (see ``named_pipes.paths``) for JSON commands
    from clients. Automatically handles ``subscribe``, ``unsubscribe``,
    ``ping``, ``get_state``, ``get_description``, ``get_help``,
    ``get_config``, ``list_interfaces``, ``get_interface`` and ``stop``.
    Custom commands are registered with the ``@server.handler("CMD")``
    decorator.

    A handler answers its caller with :meth:`reply` and tells every
    subscriber with :meth:`broadcast`. A handler that raises does not stop
    the server: the caller gets an ``error`` event and the listener carries
    on. A command that carries ``req_id`` has it echoed in the replies sent
    while its handler runs, so a client can tell which request an event
    answers.

    Only one server per name can run: a second raises
    ``ServerAlreadyRunningError``.
    """

    def __init__(
        self,
        name: str,
        *,
        description: str,
        help_text: str | None = None,
    ):
        validate_tool_name(name)
        pipe_name = tool_pipe_path(name)
        self._server_lock = acquire_server_lock(name)
        try:
            super().__init__(pipe_name, Role.SERVER)
        except BaseException:
            self._server_lock.release()
            raise
        self._tool_name = name
        self._description = description
        if help_text is None:
            # Look for HELP.md next to the concrete subclass's module file.
            subclass_file = inspect.getfile(type(self))
            help_md = Path(subclass_file).parent / "HELP.md"
            help_text = help_md.read_text() if help_md.exists() else description
        self._help_text = help_text
        self._handlers: dict[str, Handler] = {}
        self._current_request = (
            threading.local()
        )  # the command being handled, per thread
        self._register_builtin_handlers()
        self.set_state(ToolState.RUNNING)

        # On startup, remove orphaned tool pipes left by crashed servers/clients.
        # Only the server owns pipes in the directory; clients create their own
        # downstream pipe via TextNamedPipe and clean it up themselves.
        folder = str(Path(pipe_name).parent)
        tool_prefix = os.path.join(folder, TOOL_PREFIX)
        result = scan_pipes(folder)
        for orphan in result["orphaned"]:
            if orphan.startswith(tool_prefix) and orphan != pipe_name:
                try:
                    os.remove(orphan)
                except OSError:
                    pass
        remove_stale_locks(folder)  # and the lock files of servers that were killed

    # --- state management ---

    @property
    def name(self) -> str:
        """The tool name this server was started with."""
        return self._tool_name

    @property
    def pipe_path(self) -> str:
        """The pipe this server listens on."""
        return self._pipe_name

    def set_state(self, state: Enum):
        """Record *state* and tell every subscriber (``state_changed``).

        Subclasses pass members of their own state enum; the value is what
        goes on the wire.
        """
        self._state = state
        self.broadcast_message(
            json.dumps({"event": "state_changed", "state": state.value})
        )

    # --- decorator for custom commands ---

    def handler(self, cmd: str):
        """Decorator that registers a function as the handler for *cmd*.

        The registered function must accept ``(msg: dict, pid: int | None)``.
        """

        def decorator(fn: Handler) -> Handler:
            self._handlers[cmd.lower()] = fn
            return fn

        return decorator

    # --- sending helpers ---

    def send_event(self, event: str, pid: int | None = None, /, **kwargs):
        """Send ``{"event": event, ...kwargs}`` to *pid* (or broadcast if *pid* is None).

        Prefer :meth:`reply` and :meth:`broadcast`, which say which is meant.
        """
        payload = {"event": event}
        payload.update(kwargs)
        req_id = getattr(self._current_request, "req_id", None)
        if (
            req_id is not None
            and pid is not None
            and pid == getattr(self._current_request, "pid", None)
        ):
            payload.setdefault("req_id", req_id)
        self.send_message(json.dumps(payload), pid)

    def reply(self, pid: int | None, event: str, /, **fields) -> None:
        """Send *event* to the client that sent the command being handled.

        Dropped when *pid* is ``None`` (the command named no sender): an
        answer meant for one client must never reach all of them.
        """
        if pid is None:
            log.debug("no sender to answer with '%s'", event)
            return
        self.send_event(event, pid, **fields)

    def broadcast(self, event: str, **fields) -> None:
        """Send *event* to every subscriber."""
        self.send_event(event, None, **fields)

    @staticmethod
    def request_tag(msg: dict) -> dict:
        """The fields that mark an event as the answer to *msg*.

        ``req_id`` is echoed by itself in replies sent while the handler
        runs. A handler that answers later, from another thread, passes
        these along: ``self.reply(pid, "done", **tag)``.
        """
        return {"req_id": msg["req_id"]} if msg.get("req_id") is not None else {}

    # --- config hook for subclasses ---

    def _get_config(self) -> dict:
        return {}

    def _list_interfaces(self) -> list[str]:
        return ["base"]

    # --- built-in handlers ---

    def _register_builtin_handlers(self):
        @self.handler("subscribe")
        def _subscribe(msg, pid):
            if pid is None:
                log.warning(
                    "ignoring subscribe without a valid pid: %r", msg.get("pid")
                )
                return
            self.subscribe(pid)
            self.reply(pid, "subscribed")

        @self.handler("unsubscribe")
        def _unsubscribe(msg, pid):
            if pid is not None:
                self.unsubscribe(pid)  # No response per protocol spec

        @self.handler("get_description")
        def _get_description(msg, pid):
            self.reply(pid, "description", description=self._description)

        @self.handler("get_help")
        def _get_help(msg, pid):
            self.reply(pid, "help", help=self._help_text)

        @self.handler("ping")
        def _ping(msg, pid):
            self.reply(pid, "pong")

        @self.handler("get_state")
        def _get_state(msg, pid):
            self.reply(pid, "state", state=self._state.value)

        @self.handler("get_config")
        def _handle_get_config(msg, pid):
            self.reply(pid, "config", **self._get_config())

        @self.handler("list_interfaces")
        def _handle_list_interfaces(msg, pid):
            self.reply(pid, "interfaces", interfaces=self._list_interfaces())

        @self.handler("get_interface")
        def _get_interface(msg, pid):
            name = msg.get("name", "")
            if name not in INTERFACES:
                self.reply(pid, "error", message=f"unknown interface '{name}'")
                return
            if name not in self._list_interfaces():
                self.reply(
                    pid,
                    "error",
                    message=f"interface '{name}' not supported by this tool",
                )
                return
            self.reply(pid, "interface", interface=INTERFACES[name].model_dump())

        @self.handler("stop")
        def _stop(msg, pid):
            self.set_state(ToolState.STOPPING)
            self.stop()

    # --- protocol message handler ---

    def _dispatch(self, msg: dict) -> None:
        # Everything a handler is given has been checked here first.
        msg["pid"] = _sender_pid(msg.get("pid"))
        super()._dispatch(msg)

    def msg_handler_fn(self, msg: dict, pid: int | None):
        self._current_request.pid = pid
        self._current_request.req_id = msg.get("req_id")
        try:
            cmd = msg.get("cmd")
            if not isinstance(cmd, str) or not cmd:
                self.reply(pid, "error", message="message has no 'cmd'")
                return
            fn = self._handlers.get(cmd.lower())
            if fn is None:
                self._unknown_command(cmd, pid)
                return
            fn(msg, pid)
        finally:
            self._current_request.pid = self._current_request.req_id = None

    def _unknown_command(self, cmd: str, pid: int | None) -> None:
        """Answer a command nobody registered. Subclasses may say more."""
        self.reply(pid, "error", message=f"unknown command '{cmd}'")

    def on_handler_error(self, msg: dict, exc: Exception) -> None:
        """Report a handler's exception to the caller; the server carries on."""
        cmd = msg.get("cmd")
        log.exception("command %r failed", cmd)
        fields = {"cmd": cmd, "message": f"{type(exc).__name__}: {exc}"}
        if msg.get("req_id") is not None:
            fields["req_id"] = msg["req_id"]
        self.reply(msg.get("pid"), "error", **fields)

    # --- cleanup ---

    def close(self):
        super().close()
        lock = getattr(self, "_server_lock", None)
        if lock is not None:
            lock.release()
