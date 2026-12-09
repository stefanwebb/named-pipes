"""
© 2025–2026, Stefan Webb. Some Rights Reserved.

Except where otherwise noted, this work is licensed under a
Creative Commons Attribution-ShareAlike 4.0 International License
https://creativecommons.org/licenses/by-sa/4.0/deed.en

SubscriberTable — a server's downstream pipes, one per subscribed client.

Shared by the text and the binary transport, which differ only in what they
write.
"""

import logging
import os
import threading
from collections.abc import Callable

from named_pipes.utils import check_fifo, open_pipe, write_all

log = logging.getLogger(__name__)


class SubscriberTable:
    """The pipes a server writes to, keyed by the client's pid.

    Handlers run on the listener thread while a server's workers send and
    broadcast from their own; :attr:`lock` keeps the table, and every line or
    frame written to a pipe, whole. It is re-entrant, so a caller can hold it
    across several sends that must not be separated.

    A subscriber whose pipe stays full for ``timeout()`` seconds is taken to
    be dead (killed, hung or suspended) and is dropped, so that it cannot stop
    the server. A live client reads its pipe continuously and never comes
    near that.
    """

    def __init__(self, timeout: Callable[[], float], label: str = "subscriber"):
        self._timeout = timeout
        self._label = label
        self.lock = threading.RLock()
        #: pid -> (path, file descriptor) of each subscriber's pipe.
        self.entries: dict[int, tuple[str, int]] = {}

    def add(self, pid: int, path: str) -> None:
        """Start writing to the pipe at *path*, which client *pid* created.

        Subscribing again replaces the old pipe. Raises ``FileNotFoundError``
        if the pipe is not there (the client is gone, or never existed) and
        ``NotAPipeError`` if the path is not this user's named pipe.
        """
        check_fifo(path)
        # Non-blocking: a subscriber that stops reading must not stop the server.
        fd = open_pipe(path, nonblocking=True)
        with self.lock:
            self.drop(pid)
            self.entries[pid] = (path, fd)

    def drop(self, pid: int) -> str | None:
        """Forget subscriber *pid*, if it is one; return its pipe's path.

        The pipe itself is the client's: it created it and it removes it.
        """
        with self.lock:
            subscriber = self.entries.pop(pid, None)
        if subscriber is None:
            return None
        try:
            os.close(subscriber[1])
        except OSError:
            pass
        return subscriber[0]

    def clear(self) -> None:
        with self.lock:
            for pid in list(self.entries):
                self.drop(pid)

    def send(self, data: bytes, pid: int | None = None) -> None:
        """Write *data* to subscriber *pid*, or to every subscriber if ``None``.

        A pid that is not subscribed is skipped.
        """
        with self.lock:
            for target in list(self.entries) if pid is None else [pid]:
                subscriber = self.entries.get(target)
                if subscriber is None:
                    continue
                timeout = self._timeout()
                if not write_all(subscriber[1], data, timeout):
                    self.drop(target)
                    log.warning(
                        "dropped %s %s: it has not read its pipe for %g s",
                        self._label,
                        target,
                        timeout,
                    )
