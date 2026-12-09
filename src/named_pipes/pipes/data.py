"""
© 2025–2026, Stefan Webb. Some Rights Reserved.

Except where otherwise noted, this work is licensed under a
Creative Commons Attribution-ShareAlike 4.0 International License
https://creativecommons.org/licenses/by-sa/4.0/deed.en

"""

import logging
import os
import select
import struct
import threading
from abc import ABC, abstractmethod

from named_pipes.errors import FrameTooLargeError, ServerNotFoundError
from named_pipes.paths import client_pipe_path
from named_pipes.pipes.subscribers import SubscriberTable
from named_pipes.pipes.text import Role
from named_pipes.utils import ensure_pipe, open_pipe, remove_pipe

log = logging.getLogger(__name__)


class DataNamedPipe(ABC):
    """Base class for binary data named-pipe IPC.

    Upstream wire format (client → server):
        [4-byte PID big-endian][4-byte length big-endian][payload]

    Downstream wire format (server → client):
        [4-byte length big-endian][payload]  (unchanged)

    Servers open a single upstream pipe for receiving and use subscribe()
    to add downstream pipes (keyed by pid) for targeted or broadcast data.

    Clients open a downstream pipe for receiving and an upstream pipe for
    sending (with automatic PID prepending).

    Pipe paths:
        <pipe_name>                           client -> server  (one, shared)
        <pipe_name>-<pid>                     server -> client  (one per subscriber)
    """

    #: Seconds a send waits for a subscriber whose pipe is full before giving
    #: it up as dead. See ``TextNamedPipe.SEND_TIMEOUT_S``.
    SEND_TIMEOUT_S = 2.0

    #: Largest frame accepted, in bytes. The length prefix comes off the wire:
    #: without a limit, eight stray bytes could ask for a 4 GiB buffer.
    MAX_FRAME_BYTES = 256 * 1024 * 1024

    def __init__(
        self,
        pipe_name: str = "/tmp/pipe_data",
        role: Role = Role.SERVER,
        pid: int | None = None,
    ):
        self._data_closed = True  # until construction succeeds
        self._data_role = role
        self._pid = pid if pid is not None else os.getpid()
        self._data_listener_thread: threading.Thread | None = None
        self._data_pipe_name = pipe_name
        self._data_subscriber_table = SubscriberTable(
            lambda: self.SEND_TIMEOUT_S, "data subscriber"
        )
        #: pid -> (path, file descriptor) of each subscriber's pipe (servers).
        self._data_subscribers = self._data_subscriber_table.entries
        # Keeps the subscriber table and each frame whole when handlers and
        # worker threads send at the same time.
        self._data_send_lock = self._data_subscriber_table.lock
        self._data_owned_pipes: list[str] = []
        self._data_send = None

        if role is Role.SERVER:
            ensure_pipe(pipe_name)
            self._data_owned_pipes.append(pipe_name)
            self._data_recv = os.fdopen(open_pipe(pipe_name), "rb", buffering=0)
        else:
            downstream = client_pipe_path(pipe_name, self._pid)
            ensure_pipe(downstream)
            self._data_owned_pipes.append(downstream)
            self._data_recv = os.fdopen(open_pipe(downstream), "rb", buffering=0)
            try:
                self._data_send = os.fdopen(open_pipe(pipe_name), "wb", buffering=0)
            except FileNotFoundError:
                self._data_recv.close()
                remove_pipe(downstream)
                raise ServerNotFoundError(pipe_name) from None
        self._data_stop_r, self._data_stop_w = os.pipe()
        self._data_closed = False

    # --- subscribe / unsubscribe (server only) ---

    def subscribe(self, pid: int, filepath: str | None = None):
        """Start sending to client *pid*, on the pipe ``<filepath>-<pid>``.

        The client creates that pipe before it asks to subscribe; a pipe that
        is not there raises ``FileNotFoundError``.
        """
        if self._data_role is not Role.SERVER:
            raise RuntimeError("subscribe is only available on servers")
        self._data_subscriber_table.add(
            pid, client_pipe_path(filepath or self._data_pipe_name, pid)
        )

    def unsubscribe(self, pid: int):
        """Close the downstream pipe for *pid* on the server side.

        The pipe stays where it is: the client created it, still holds it
        open, and may subscribe again.
        """
        if self._data_role is not Role.SERVER:
            raise RuntimeError("unsubscribe is only available on servers")
        self._data_subscriber_table.drop(pid)

    # --- data pipe ---

    def _read_exact(self, n: int) -> bytes:
        """Read exactly *n* bytes of a frame.

        One ``read()`` on a pipe returns what the pipe holds, which is at most
        its buffer (64 KiB on Linux, 16 to 64 KiB on macOS), so a larger frame
        arrives in pieces. Raises ``InterruptedError`` if :meth:`stop_data` is
        called while the rest of a frame is awaited.
        """
        buf = bytearray(n)
        view = memoryview(buf)
        got = 0
        while got < n:
            recv_fd = self._data_recv.fileno()
            readable, _, _ = select.select([recv_fd, self._data_stop_r], [], [])
            if recv_fd not in readable:
                raise InterruptedError("data pipe stopped in the middle of a frame")
            count = self._data_recv.readinto(view[got:])
            if not count:
                raise EOFError("data pipe closed in the middle of a frame")
            got += count
        return bytes(buf)

    @staticmethod
    def _write_blocking(f, frame: bytes) -> None:
        """Write the whole of *frame*, however many writes the pipe takes."""
        view = memoryview(frame)
        while view:
            view = view[f.write(view) :]

    def recv_data(self) -> tuple[int | None, bytes]:
        """Read one data frame.

        Server: reads ``[4-byte PID][4-byte length][payload]``; returns ``(pid, payload)``.
        Client: reads ``[4-byte length][payload]``; returns ``(None, payload)``.

        Raises ``FrameTooLargeError`` for a length above ``MAX_FRAME_BYTES``.
        The stream cannot be read past such a frame: nothing marks where the
        next one starts.
        """
        if self._data_role is Role.SERVER:
            pid, length = struct.unpack(">II", self._read_exact(8))
        else:
            pid = None
            (length,) = struct.unpack(">I", self._read_exact(4))
        if length > self.MAX_FRAME_BYTES:
            raise FrameTooLargeError(
                f"frame of {length} bytes exceeds the {self.MAX_FRAME_BYTES} byte limit"
            )
        return pid, self._read_exact(length)

    def send_data(self, data: bytes, pid: int | None = None):
        """Send *data* to one subscriber (*pid* given) or upstream (client).

        Server with pid: send length-prefixed frame to that subscriber.
        Server with pid=None: broadcast to all subscribers.
        Client: prepend own PID then send upstream.

        Header and payload go out in one write, which the kernel keeps whole
        for frames up to ``PIPE_BUF`` (512 bytes on macOS, 4096 on Linux).
        Larger frames from several clients to one server can still interleave.
        """
        if self._data_role is Role.SERVER:
            frame = struct.pack(">I", len(data)) + data
            self._data_subscriber_table.send(frame, pid)
            return
        frame = struct.pack(">II", self._pid, len(data)) + data
        with self._data_send_lock:
            self._write_blocking(self._data_send, frame)

    def broadcast_data(self, data: bytes):
        """Send *data* to all subscribers (server only convenience alias)."""
        self.send_data(data, pid=None)

    # --- abstract handler ---

    @abstractmethod
    def data_handler_fn(self, data: bytes, pid: int | None):
        """Called for each incoming data payload.

        *pid* is the sender's PID (server side) or ``None`` (client side).
        """

    # --- listen loop ---

    def stop_data(self):
        """Unblock the listen_data() loop."""
        try:
            os.write(self._data_stop_w, b"\x00")
        except (OSError, AttributeError):
            pass

    def listen_data(self) -> threading.Event:
        """Start a background thread that dispatches data until stop_data().

        Returns a threading.Event that is set when the listener thread exits.
        """
        done = threading.Event()

        def _data_loop():
            try:
                while True:
                    readable, _, _ = select.select(
                        [self._data_recv.fileno(), self._data_stop_r], [], []
                    )
                    if self._data_stop_r in readable:
                        break
                    try:
                        pid, data = self.recv_data()
                    except InterruptedError:
                        break  # stopped while a frame was arriving
                    except FrameTooLargeError as exc:
                        # The stream is out of step and cannot be resynchronised.
                        log.error("data listener stopped: %s", exc)
                        break
                    try:
                        self.data_handler_fn(data, pid)
                    except Exception:
                        log.exception("data handler failed")
            finally:
                done.set()

        self._data_listener_thread = threading.Thread(target=_data_loop, daemon=True)
        self._data_listener_thread.start()
        return done

    def close_data(self):
        """Stop listening, close every pipe and remove the ones we created."""
        if getattr(self, "_data_closed", True):
            return
        self._data_closed = True
        self.stop_data()
        thread, self._data_listener_thread = self._data_listener_thread, None
        if thread is not None and thread is not threading.current_thread():
            thread.join()
        self._data_recv.close()
        self._data_subscriber_table.clear()
        if self._data_send is not None:
            self._data_send.close()
        for fd in (self._data_stop_r, self._data_stop_w):
            try:
                os.close(fd)
            except OSError:
                pass
        for path in self._data_owned_pipes:
            remove_pipe(path)

    def _close_data(self):
        """Deprecated spelling of :meth:`close_data`."""
        self.close_data()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close_data()
