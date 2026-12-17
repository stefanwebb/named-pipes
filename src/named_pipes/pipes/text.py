"""
© 2025–2026, Stefan Webb. Some Rights Reserved.

Except where otherwise noted, this work is licensed under a
Creative Commons Attribution-ShareAlike 4.0 International License
https://creativecommons.org/licenses/by-sa/4.0/deed.en

"""

import json
import logging
import os
import select
import threading
import time
from abc import ABC, abstractmethod
from collections import deque
from enum import Enum

from named_pipes.errors import ServerNotFoundError, ServerNotRespondingError
from named_pipes.paths import client_pipe_path
from named_pipes.pipes.subscribers import SubscriberTable
from named_pipes.utils import ensure_pipe, open_pipe, remove_pipe, write_all

log = logging.getLogger(__name__)


class Role(Enum):
    SERVER = "server"
    CLIENT = "client"


class TextNamedPipe(ABC):
    """Base class for text/message named-pipe IPC.

    Servers open a single upstream pipe for receiving and use subscribe()
    to add downstream pipes (keyed by pid) for broadcasting replies.

    Clients open a single downstream pipe for receiving.

    Pipe paths:
        <pipe_name>                           client -> server  (one, shared)
        <pipe_name>-<pid>                     server -> client  (one per subscriber)

    Messages are JSON objects, one per line, UTF-8. Anything else on the pipe
    is reported and discarded: one bad message, or one handler that raises,
    must not take the listener thread down with it.
    """

    #: Seconds a send waits for a reader whose pipe is full. A subscriber
    #: that has not made room by then is taken to be dead (killed, hung or
    #: suspended) and is dropped, so that it cannot stop the server. A live
    #: client reads its pipe continuously and never comes near this. A client
    #: whose server has not made room raises ``ServerNotRespondingError``.
    SEND_TIMEOUT_S = 2.0

    #: Longest line accepted, in bytes. A sender that never writes a newline
    #: would otherwise make the receiver buffer without end.
    MAX_LINE_BYTES = 64 * 1024 * 1024

    def __init__(
        self,
        pipe_name: str = "/tmp/pipe",
        role: Role = Role.SERVER,
        pid: int | None = None,
    ):
        self._closed = True  # until construction succeeds; see __del__
        self._role = role
        self._pid = pid if pid is not None else os.getpid()
        self._pipe_name = pipe_name
        self._text_listener_thread: threading.Thread | None = None
        self._stop_requested = threading.Event()
        # Reassembly state: bytes read that do not yet end in a newline, and
        # complete lines not yet handed out.
        self._recv_buf = bytearray()
        self._text_lines: deque[bytes] = deque()
        self._subscriber_table = SubscriberTable(
            lambda: self.SEND_TIMEOUT_S, "subscriber"
        )
        #: pid -> (path, file descriptor) of each subscriber's pipe (servers).
        self._subscribers = self._subscriber_table.entries
        # One lock keeps the subscriber table and each line written to a pipe
        # whole; hold it across sends that must reach clients back to back.
        self._send_lock = self._subscriber_table.lock
        self._owned_pipes: list[str] = []
        self._send_fd: int | None = None

        if role is Role.SERVER:
            ensure_pipe(pipe_name)
            self._owned_pipes.append(pipe_name)
            self._recv_fd = open_pipe(pipe_name, nonblocking=True)
        else:
            downstream = client_pipe_path(pipe_name, self._pid)
            ensure_pipe(downstream)
            self._owned_pipes.append(downstream)
            self._recv_fd = open_pipe(downstream, nonblocking=True)
            try:
                self._send_fd = open_pipe(pipe_name, nonblocking=True)
            except FileNotFoundError:
                os.close(self._recv_fd)
                remove_pipe(downstream)
                raise ServerNotFoundError(pipe_name) from None
        self._text_stop_r, self._text_stop_w = os.pipe()
        self._closed = False

    # --- subscribe / unsubscribe (server only) ---

    def subscribe(self, pid: int, filepath: str | None = None):
        """Start sending to client *pid*, on the pipe ``<filepath>-<pid>``.

        The client creates that pipe before it asks to subscribe; a pipe that
        is not there raises ``FileNotFoundError``.
        """
        if self._role is not Role.SERVER:
            raise RuntimeError("subscribe is only available on servers")
        self._subscriber_table.add(
            pid, client_pipe_path(filepath or self._pipe_name, pid)
        )

    def unsubscribe(self, pid: int):
        """Close the downstream pipe for *pid* on the server side."""
        if self._role is not Role.SERVER:
            raise RuntimeError("unsubscribe is only available on servers")
        self._subscriber_table.drop(pid)

    def has_subscriber(self, pid: int) -> bool:
        """True if *pid* is subscribed and its pipe is still there."""
        with self._subscriber_table.lock:
            subscriber = self._subscribers.get(pid)
            return subscriber is not None and os.path.exists(subscriber[0])

    # --- receiving ---

    def _read_available(self) -> None:
        """Move every complete line the pipe holds now into ``_text_lines``.

        Never blocks: the descriptor is non-blocking, so a sender that stops
        half-way through a line leaves the rest in ``_recv_buf`` and the
        listener free to be stopped.
        """
        while True:
            try:
                chunk = os.read(self._recv_fd, 65536)
            except BlockingIOError:
                break
            except InterruptedError:
                continue
            if not chunk:
                break
            self._recv_buf += chunk
            if len(chunk) < 65536:
                break
        if b"\n" in self._recv_buf:
            *lines, rest = bytes(self._recv_buf).split(b"\n")
            self._recv_buf = bytearray(rest)
            self._text_lines.extend(line for line in lines if line.strip())
        if len(self._recv_buf) > self.MAX_LINE_BYTES:
            log.warning(
                "discarding %d bytes with no newline (limit %d)",
                len(self._recv_buf),
                self.MAX_LINE_BYTES,
            )
            self._recv_buf.clear()

    @staticmethod
    def _parse_line(line: bytes | str) -> dict | None:
        """Parse one line; report and return ``None`` unless it is a JSON object."""
        try:
            msg = json.loads(line)
        except (json.JSONDecodeError, UnicodeDecodeError) as exc:
            log.warning("discarding malformed message (%s): %s", exc, _preview(line))
            return None
        if not isinstance(msg, dict):
            log.warning("discarding message that is not an object: %s", _preview(line))
            return None
        return msg

    def recv_message(self, timeout: float | None = None) -> dict | None:
        """Wait for one line and return its message.

        ``None`` if the line was not a JSON object, if :meth:`stop` was
        called, or if *timeout* seconds passed with nothing complete to read.
        Only for callers that do not use :meth:`listen`.
        """
        deadline = None if timeout is None else time.monotonic() + timeout
        while not self._text_lines:
            remaining = None if deadline is None else deadline - time.monotonic()
            if remaining is not None and remaining <= 0:
                return None
            readable, _, _ = select.select(
                [self._recv_fd, self._text_stop_r], [], [], remaining
            )
            if self._text_stop_r in readable or not readable:
                return None
            self._read_available()
        return self._parse_line(self._text_lines.popleft())

    # --- sending ---

    def send_message(self, data: str, pid: int | None = None):
        """Send *data* to one subscriber (*pid* given) or all subscribers (*pid* = None).

        On the client side the *pid* parameter is ignored and the message is
        written to the upstream pipe; ``ServerNotRespondingError`` if the
        server has stopped reading it.
        """
        line = (data + "\n").encode()
        if self._role is Role.SERVER:
            self._subscriber_table.send(line, pid)
            return
        with self._send_lock:
            if self._send_fd is None:
                raise OSError("pipe is closed")
            if not write_all(self._send_fd, line, self.SEND_TIMEOUT_S):
                raise ServerNotRespondingError(
                    f"server at '{self._pipe_name}' has not read its pipe for "
                    f"{self.SEND_TIMEOUT_S:g} s"
                )

    def broadcast_message(self, data: str):
        """Send *data* to all subscribers (server only convenience alias)."""
        self.send_message(data, pid=None)

    # --- abstract handler ---

    @abstractmethod
    def msg_handler_fn(self, msg: dict, pid: int | None):
        """Called for each incoming message.

        *pid* is the sender's process ID extracted from the message (server
        side) or ``None`` when receiving a server response on the client side.
        """

    def on_handler_error(self, msg: dict, exc: Exception) -> None:
        """Called when :meth:`msg_handler_fn` raises. The listener carries on."""
        log.exception("handler failed for message %s", _preview(json.dumps(msg)))

    def _dispatch(self, msg: dict) -> None:
        try:
            self.msg_handler_fn(msg, msg.get("pid"))
        except Exception as exc:
            try:
                self.on_handler_error(msg, exc)
            except Exception:
                log.exception("error handler failed")

    # --- listen loop ---

    def stop(self):
        """Unblock the listen() loop."""
        self._stop_requested.set()
        try:
            os.write(self._text_stop_w, b"\x00")
        except (OSError, AttributeError):
            pass

    def listen(self) -> threading.Event:
        """Start a background thread that dispatches messages until stop().

        Returns a threading.Event that is set when the listener thread exits.
        """
        done = threading.Event()

        def _msg_loop():
            try:
                while not self._stop_requested.is_set():
                    readable, _, _ = select.select(
                        [self._recv_fd, self._text_stop_r], [], []
                    )
                    if self._text_stop_r in readable:
                        break
                    self._read_available()
                    while self._text_lines and not self._stop_requested.is_set():
                        msg = self._parse_line(self._text_lines.popleft())
                        if msg is not None:
                            self._dispatch(msg)
            except Exception:
                log.exception("listener for '%s' stopped", self._pipe_name)
            finally:
                done.set()

        self._text_listener_thread = threading.Thread(target=_msg_loop, daemon=True)
        self._text_listener_thread.start()
        return done

    # --- cleanup ---

    def close(self):
        """Stop listening, close every pipe and remove the ones we created."""
        if self._closed:
            return
        self._closed = True
        self.stop()
        thread, self._text_listener_thread = self._text_listener_thread, None
        if thread is not None and thread is not threading.current_thread():
            thread.join()
        self._subscriber_table.clear()
        for fd in (self._recv_fd, self._send_fd, self._text_stop_r, self._text_stop_w):
            if fd is None:
                continue
            try:
                os.close(fd)
            except OSError:
                pass
        self._send_fd = None
        for path in self._owned_pipes:
            remove_pipe(path)

    def _close(self):
        """Deprecated spelling of :meth:`close`, kept for subclasses that
        still override it: leaving a ``with`` block goes through here."""
        self.close()

    def __del__(self):
        try:
            if not getattr(self, "_closed", True):
                self.close()
        except Exception:
            pass

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self._close()


def _preview(line: bytes | str, limit: int = 120) -> str:
    text = line.decode("utf-8", "replace") if isinstance(line, bytes) else line
    return text[:limit] + ("..." if len(text) > limit else "")
