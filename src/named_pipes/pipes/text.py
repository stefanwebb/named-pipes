"""
© 2025–2026, Stefan Webb. Some Rights Reserved.

Except where otherwise noted, this work is licensed under a
Creative Commons Attribution-ShareAlike 4.0 International License
https://creativecommons.org/licenses/by-sa/4.0/deed.en

"""

import fcntl
import json
import os
import select
import sys
import threading
from abc import ABC, abstractmethod
from enum import Enum

from named_pipes.utils import ensure_pipe, remove_pipe, write_all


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
    """

    #: Seconds a send waits for a subscriber whose pipe is full. A subscriber
    #: that has not made room by then is taken to be dead (killed, hung or
    #: suspended) and is dropped, so that it cannot stop the server. A live
    #: client reads its pipe continuously and never comes near this.
    SEND_TIMEOUT_S = 2.0

    def __init__(
        self,
        pipe_name: str = "/tmp/pipe",
        role: Role = Role.SERVER,
        pid: int | None = None,
    ):
        self._role = role
        self._pid = pid if pid is not None else os.getpid()
        self._text_stop_r, self._text_stop_w = os.pipe()
        self._text_listener_thread: threading.Thread | None = None
        # Handlers run on the listener thread while a server's workers send
        # and broadcast from their own: one lock keeps the subscriber table
        # and each line written to a pipe whole.
        self._send_lock = threading.RLock()
        # Reassembly state for messages larger than one atomic pipe write.
        self._text_partial: str = ""
        self._text_pending: list[str] = []

        self._closed = False
        self._pipe_name = pipe_name
        if role is Role.SERVER:
            ensure_pipe(pipe_name)
            self._msg_recv = os.fdopen(os.open(pipe_name, os.O_RDWR), "r", buffering=1)
            self._owned_pipes = [pipe_name]
            #: pid -> (path, file descriptor) of each subscriber's pipe.
            self._subscribers: dict[int, tuple[str, int]] = {}
        else:
            downstream = f"{pipe_name}-{self._pid}"
            ensure_pipe(downstream)
            self._owned_pipes = [downstream]
            self._msg_recv = os.fdopen(os.open(downstream, os.O_RDWR), "r", buffering=1)
            try:
                self._msg_send = os.fdopen(
                    os.open(pipe_name, os.O_RDWR), "w", buffering=1
                )
            except FileNotFoundError:
                self._msg_recv.close()
                remove_pipe(downstream)
                print(
                    f"Error: server pipe '{pipe_name}' not found. Is the server running?"
                )
                raise SystemExit(1)

    # --- subscribe / unsubscribe (server only) ---

    def subscribe(self, pid: int, filepath: str | None = None):
        """Add a downstream pipe for *pid*.  Opens ``<filepath>-<pid>``."""
        if self._role is not Role.SERVER:
            raise RuntimeError("subscribe is only available on servers")
        path = f"{filepath or self._pipe_name}-{pid}"
        ensure_pipe(path)
        # Non-blocking: a subscriber that stops reading must not stop the server.
        fd = os.open(path, os.O_RDWR | os.O_NONBLOCK)
        with self._send_lock:
            self._drop(pid)  # subscribing again replaces the old pipe
            self._subscribers[pid] = (path, fd)

    def unsubscribe(self, pid: int):
        """Close the downstream pipe for *pid* on the server side."""
        if self._role is not Role.SERVER:
            raise RuntimeError("unsubscribe is only available on servers")
        with self._send_lock:
            self._drop(pid)

    def _drop(self, pid: int) -> None:
        """Forget subscriber *pid*, if it is one, and close its pipe."""
        subscriber = self._subscribers.pop(pid, None)
        if subscriber is not None:
            try:
                os.close(subscriber[1])
            except OSError:
                pass

    def _deliver(self, pid: int, line: bytes) -> None:
        """Write *line* to subscriber *pid*, or give the subscriber up."""
        subscriber = self._subscribers.get(pid)
        if subscriber is None:
            return
        if not write_all(subscriber[1], line, self.SEND_TIMEOUT_S):
            self._drop(pid)
            print(
                f"[named-pipes] dropped subscriber {pid}: it has not read its "
                f"pipe for {self.SEND_TIMEOUT_S:g} s",
                file=sys.stderr,
                flush=True,
            )

    # --- message pipe ---

    def _take_lines(self, chunk: str) -> list[str]:
        """Accumulate *chunk* and return the COMPLETE lines now available.

        A non-blocking readline() returns a partial line when a large message
        is still being written, so the tail is held back until the rest of it
        arrives. Without this, a torn line reaches json.loads and the decode
        error kills the listener thread.
        """
        if not chunk:
            return []
        buf = self._text_partial + chunk
        parts = buf.split("\n")
        self._text_partial = parts.pop()  # "" when buf ended on a newline
        return [p for p in parts if p.strip()]

    @staticmethod
    def _parse_line(line: str) -> dict | None:
        """Parse one line, reporting rather than raising on malformed JSON.

        A single bad message must not take the listener thread down with it.
        """
        try:
            return json.loads(line)
        except json.JSONDecodeError as exc:
            preview = line[:120] + ("..." if len(line) > 120 else "")
            print(f"[named-pipes] discarding malformed message ({exc}): {preview}")
            return None

    def recv_message(self) -> dict | None:
        """Read one complete JSON message, or None if none was available."""
        lines = self._take_lines(self._msg_recv.readline())
        if not lines:
            return None
        first, *rest = lines
        self._text_pending.extend(rest)
        return self._parse_line(first)

    def send_message(self, data: str, pid: int | None = None):
        """Send *data* to one subscriber (*pid* given) or all subscribers (*pid* = None).

        On the client side the *pid* parameter is ignored and the message is
        written to the upstream pipe.
        """
        with self._send_lock:
            if self._role is Role.SERVER:
                line = (data + "\n").encode()
                for target in list(self._subscribers) if pid is None else [pid]:
                    self._deliver(target, line)
            else:
                self._msg_send.write(data + "\n")
                self._msg_send.flush()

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

    # --- listen loop ---

    def stop(self):
        """Unblock the listen() loop."""
        try:
            os.write(self._text_stop_w, b"\x00")
        except OSError:
            pass

    def listen(self) -> threading.Event:
        """Start a background thread that dispatches messages until stop().

        Returns a threading.Event that is set when the listener thread exits.
        """
        done = threading.Event()

        def _msg_loop():
            try:
                while True:
                    readable, _, _ = select.select(
                        [self._msg_recv, self._text_stop_r], [], []
                    )
                    if self._text_stop_r in readable:
                        break
                    msg = self.recv_message()
                    if msg:
                        self.msg_handler_fn(msg, msg.get("pid"))
                    self._drain_buffered_messages()
            finally:
                done.set()

        self._text_listener_thread = threading.Thread(target=_msg_loop, daemon=True)
        self._text_listener_thread.start()
        return done

    def _drain_buffered_messages(self):
        # select() only sees the kernel-side pipe state; readline() may
        # have pulled additional complete lines into Python's buffer.
        # Flip the fd non-blocking and drain them here so they aren't
        # stranded until another kernel-side write wakes select().
        fd = self._msg_recv.fileno()
        flags = fcntl.fcntl(fd, fcntl.F_GETFL)
        fcntl.fcntl(fd, fcntl.F_SETFL, flags | os.O_NONBLOCK)
        try:
            while self._text_pending:
                msg = self._parse_line(self._text_pending.pop(0))
                if msg:
                    self.msg_handler_fn(msg, msg.get("pid"))
            while True:
                try:
                    chunk = self._msg_recv.readline()
                except BlockingIOError:
                    return
                if not chunk:
                    return
                for line in self._take_lines(chunk):
                    msg = self._parse_line(line)
                    if msg:
                        self.msg_handler_fn(msg, msg.get("pid"))
        finally:
            fcntl.fcntl(fd, fcntl.F_SETFL, flags)

    def _close(self):
        if self._closed:
            return
        self._closed = True
        self.stop()
        if self._text_listener_thread is not None:
            self._text_listener_thread.join()
            self._text_listener_thread = None
        self._msg_recv.close()
        if self._role is Role.SERVER:
            for pid in list(self._subscribers):
                self.unsubscribe(pid)
        elif hasattr(self, "_msg_send"):
            self._msg_send.close()
        for fd in (self._text_stop_r, self._text_stop_w):
            try:
                os.close(fd)
            except OSError:
                pass
        for path in self._owned_pipes:
            remove_pipe(path)

    def __del__(self):
        self._close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self._close()
