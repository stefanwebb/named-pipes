"""
© 2025–2026, Stefan Webb. Some Rights Reserved.

Except where otherwise noted, this work is licensed under a
Creative Commons Attribution-ShareAlike 4.0 International License
https://creativecommons.org/licenses/by-sa/4.0/deed.en

Tests for DataNamedPipe, the length-prefixed binary transport, over real FIFOs.
"""

import os
import struct
import threading
import time

import pytest

from named_pipes.pipes.data import DataNamedPipe
from named_pipes.pipes.text import Role


class Collector(DataNamedPipe):
    """Keeps every frame it receives."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.frames: list[tuple[int | None, bytes]] = []
        self._arrived = threading.Condition()

    def data_handler_fn(self, data, pid):
        with self._arrived:
            self.frames.append((pid, data))
            self._arrived.notify_all()

    def wait_for(self, count: int, timeout: float = 10) -> bool:
        with self._arrived:
            return self._arrived.wait_for(lambda: len(self.frames) >= count, timeout)


@pytest.fixture
def pair(tmp_path):
    name = str(tmp_path / "data")
    with (
        Collector(name, Role.SERVER) as server,
        Collector(name, Role.CLIENT) as client,
    ):
        server.subscribe(os.getpid())
        server.listen_data()
        client.listen_data()
        yield server, client


#: Sizes around the limits that matter: empty, one byte, PIPE_BUF on macOS and
#: Linux, the pipe buffer (16 to 64 KiB), and well past it.
SIZES = (0, 1, 512, 4096, 16384, 65536, 65537, 200_000, 1_000_000)


def test_frames_larger_than_the_pipe_buffer_arrive_whole_from_the_server(pair):
    server, client = pair
    payloads = [os.urandom(size) for size in SIZES]
    for payload in payloads:
        server.send_data(payload, os.getpid())
    assert client.wait_for(len(payloads))
    assert [data for _, data in client.frames] == payloads
    assert all(pid is None for pid, _ in client.frames)


def test_frames_larger_than_the_pipe_buffer_arrive_whole_from_the_client(pair):
    server, client = pair
    payloads = [os.urandom(size) for size in SIZES]
    for payload in payloads:
        client.send_data(payload)
    assert server.wait_for(len(payloads))
    assert server.frames == [(os.getpid(), payload) for payload in payloads]


def test_broadcast_reaches_every_subscriber_whole(pair):
    server, client = pair
    payload = os.urandom(200_000)
    server.broadcast_data(payload)
    assert client.wait_for(1)
    assert client.frames == [(None, payload)]


def test_two_threads_sending_do_not_mix_their_frames(pair):
    server, client = pair
    a, b = b"a" * 150_000, b"b" * 150_000

    def send(payload):
        for _ in range(5):
            server.send_data(payload, os.getpid())

    threads = [threading.Thread(target=send, args=(p,)) for p in (a, b)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(10)
    assert client.wait_for(10)
    received = [data for _, data in client.frames]
    assert sorted(received) == [a] * 5 + [b] * 5


def test_stopping_does_not_wait_for_a_frame_that_never_finishes(tmp_path):
    name = str(tmp_path / "data")
    with Collector(name, Role.SERVER) as server:
        done = server.listen_data()
        # A client that died after the header and half of its payload.
        fd = os.open(name, os.O_RDWR)
        try:
            os.write(fd, struct.pack(">II", 1234, 1000) + b"x" * 500)
            server.stop_data()
            assert done.wait(5), "the listener is stuck waiting for the frame"
        finally:
            os.close(fd)
    assert server.frames == []


def test_a_subscriber_that_stops_reading_does_not_block_the_server(pair, monkeypatch):
    server, client = pair
    monkeypatch.setattr(Collector, "SEND_TIMEOUT_S", 0.3)
    dead = 900_800  # subscribed, then gone: nobody reads its pipe
    os.mkfifo(f"{server._data_pipe_name}-{dead}")  # left behind by the dead client
    server.subscribe(dead)
    payloads = [os.urandom(100_000) for _ in range(5)]

    started = time.monotonic()
    for payload in payloads:
        server.broadcast_data(payload)
    assert time.monotonic() - started < 5, "the server waited on a pipe nobody reads"

    assert dead not in server._data_subscribers
    assert client.wait_for(len(payloads))
    assert [
        data for _, data in client.frames
    ] == payloads  # the live one missed nothing
    server.unsubscribe(dead)  # already dropped: nothing to do
