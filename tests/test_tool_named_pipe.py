"""
© 2025–2026, Stefan Webb. Some Rights Reserved.

Except where otherwise noted, this work is licensed under a
Creative Commons Attribution-ShareAlike 4.0 International License
https://creativecommons.org/licenses/by-sa/4.0/deed.en

Unit tests for tool_named_pipe.ToolServer (no real FIFOs created).
"""

import json
from unittest.mock import MagicMock, patch

import pytest

from named_pipes.paths import client_pipe_path, tool_pipe_path
from named_pipes.pipes import text as text_named_pipe
from named_pipes.tools.server import ToolServer


@pytest.fixture
def pipe_dir(tmp_path, monkeypatch):
    """A private pipe directory for the tests that create real FIFOs."""
    monkeypatch.setenv("NAMED_PIPES_DIR", str(tmp_path))
    return tmp_path


# ---------------------------------------------------------------------------
# Helper
# ---------------------------------------------------------------------------


def make_tool(**kwargs):
    """Return a ToolServer with all filesystem calls patched out."""
    defaults = {"description": "A test tool", "help_text": "Test help text"}
    defaults.update(kwargs)
    with (
        patch.object(text_named_pipe, "ensure_pipe"),
        patch.object(text_named_pipe.os, "pipe", return_value=(-1, -1)),
        patch.object(text_named_pipe, "open_pipe", return_value=-1),
        patch("named_pipes.tools.server.acquire_server_lock"),
        patch("named_pipes.tools.server.remove_stale_locks"),
        patch(
            "named_pipes.tools.server.scan_pipes",
            return_value={"connected": [], "orphaned": []},
        ),
    ):
        tool = ToolServer("test-tool", **defaults)
    return tool


# ---------------------------------------------------------------------------
# TestProtocolCommands
# ---------------------------------------------------------------------------


class TestProtocolCommands:
    def test_subscribe(self):
        tool = make_tool()
        tool.subscribe = MagicMock()
        tool.send_event = MagicMock()

        tool.msg_handler_fn({"cmd": "subscribe", "pid": 1234}, 1234)

        tool.subscribe.assert_called_once_with(1234)
        tool.send_event.assert_called_once_with("subscribed", 1234)

    def test_unsubscribe(self):
        tool = make_tool()
        tool.unsubscribe = MagicMock()

        tool.msg_handler_fn({"cmd": "unsubscribe", "pid": 1234}, 1234)

        tool.unsubscribe.assert_called_once_with(1234)

    def test_description(self):
        tool = make_tool(description="My cool tool")
        tool.send_event = MagicMock()

        tool.msg_handler_fn({"cmd": "get_description", "pid": 1}, 1)

        tool.send_event.assert_called_once_with(
            "description", 1, description="My cool tool"
        )

    def test_help(self):
        tool = make_tool(help_text="Use me like this")
        tool.send_event = MagicMock()

        tool.msg_handler_fn({"cmd": "get_help", "pid": 1}, 1)

        tool.send_event.assert_called_once_with("help", 1, help="Use me like this")

    def test_stop(self):
        tool = make_tool()
        tool.broadcast_message = MagicMock()
        tool.stop = MagicMock()

        tool.msg_handler_fn({"cmd": "stop", "pid": 1}, 1)

        tool.broadcast_message.assert_any_call(
            json.dumps({"event": "state_changed", "state": "stopping"})
        )
        tool.stop.assert_called_once()

    def test_unknown_command(self):
        tool = make_tool()
        tool.send_event = MagicMock()

        tool.msg_handler_fn({"cmd": "nosuch", "pid": 1}, 1)

        tool.send_event.assert_called_once_with(
            "error", 1, message="unknown command 'nosuch'"
        )


# ---------------------------------------------------------------------------
# TestCustomDispatch
# ---------------------------------------------------------------------------


class TestCustomDispatch:
    def test_decorated_handler_is_called_with_msg_and_pid(self):
        tool = make_tool()
        mock_handler = MagicMock()

        assert tool.handler("echo")(mock_handler) is mock_handler

        msg = {"cmd": "echo", "pid": 1, "text": "hello"}
        tool.msg_handler_fn(msg, 1)

        mock_handler.assert_called_once_with(msg, 1)


# ---------------------------------------------------------------------------
# TestInterfaces
# ---------------------------------------------------------------------------


class _ArdyLikeTool(ToolServer):
    def _list_interfaces(self) -> list[str]:
        return ["base", "ardy"]


def make_ardy_like_tool():
    with (
        patch.object(text_named_pipe, "ensure_pipe"),
        patch.object(text_named_pipe.os, "pipe", return_value=(-1, -1)),
        patch.object(text_named_pipe, "open_pipe", return_value=-1),
        patch("named_pipes.tools.server.acquire_server_lock"),
        patch("named_pipes.tools.server.remove_stale_locks"),
        patch(
            "named_pipes.tools.server.scan_pipes",
            return_value={"connected": [], "orphaned": []},
        ),
    ):
        return _ArdyLikeTool("ardy-like", description="d", help_text="h")


class TestInterfaces:
    def test_get_interface_ardy(self):
        from named_pipes.interfaces import ARDY

        tool = make_ardy_like_tool()
        tool.send_event = MagicMock()

        tool.msg_handler_fn({"cmd": "get_interface", "pid": 1, "name": "ardy"}, 1)

        tool.send_event.assert_called_once_with(
            "interface", 1, interface=ARDY.model_dump()
        )

    def test_get_interface_not_supported_by_tool(self):
        tool = make_tool()
        tool.send_event = MagicMock()

        tool.msg_handler_fn({"cmd": "get_interface", "pid": 1, "name": "ardy"}, 1)

        tool.send_event.assert_called_once_with(
            "error", 1, message="interface 'ardy' not supported by this tool"
        )


# ---------------------------------------------------------------------------
# Threads (real FIFOs)
# ---------------------------------------------------------------------------


def test_broadcasting_while_clients_come_and_go(pipe_dir):
    """A worker thread broadcasts while the listener (un)subscribes clients."""
    import os
    import threading
    import time

    name = f"t{os.getpid()}churn"
    errors: list[BaseException] = []
    stop = threading.Event()
    with ToolServer(name, description="stub", help_text="stub") as server:

        def broadcast():
            try:
                # Nobody reads these pipes, and a full pipe blocks its writer:
                # 300 short lines stay far below the smallest pipe buffer.
                for _ in range(300):
                    if stop.is_set():
                        break
                    server.send_event("tick")
                    time.sleep(0.0002)
            except BaseException as exc:
                errors.append(exc)

        worker = threading.Thread(target=broadcast)
        worker.start()
        paths = []
        try:
            i = 0
            while worker.is_alive() or i < 50:
                pid = 900_000 + i
                paths.append(client_pipe_path(tool_pipe_path(name), pid))
                os.mkfifo(paths[-1])  # the client creates its own pipe
                server.subscribe(pid)
                if i >= 3:
                    server.unsubscribe(pid - 3)
                i += 1
        finally:
            stop.set()
            worker.join(10)
            for path in paths:
                os.remove(path)
    assert errors == []


def test_scanning_survives_a_pipe_removed_meanwhile(tmp_path, monkeypatch):
    """A client can remove its pipe between the listing and the look at it."""
    import os

    from named_pipes import utils

    kept = str(tmp_path / "tool-kept")
    os.mkfifo(kept)
    gone = str(tmp_path / "tool-gone")  # listed, then removed by its owner
    monkeypatch.setattr(utils, "list_fifos", lambda folder, prefix: [gone, kept])

    result = utils.scan_pipes(str(tmp_path))
    assert result == {"connected": [], "orphaned": [kept]}


# ---------------------------------------------------------------------------
# A subscriber that stops reading (real FIFOs)
# ---------------------------------------------------------------------------


def test_a_client_that_stops_reading_does_not_block_the_server(
    pipe_dir, monkeypatch, caplog
):
    """Killed, hung or suspended: its pipe fills, and the server must go on."""
    import os
    import threading
    import time

    from named_pipes.tools.client import ToolClient

    monkeypatch.setattr(ToolServer, "SEND_TIMEOUT_S", 0.3)
    name = f"t{os.getpid()}dead"
    dead = 900_500  # subscribed, then gone: nobody reads its pipe
    dead_path = client_pipe_path(tool_pipe_path(name), dead)
    with ToolServer(name, description="stub", help_text="stub") as server:
        server.listen()
        os.mkfifo(dead_path)  # left behind by the dead client
        server.subscribe(dead)
        try:
            with ToolClient(name) as live:
                got: list[dict] = []
                done, ponged = threading.Event(), threading.Event()

                @live.on("tick")
                def _(msg):
                    got.append(msg)
                    if len(got) == 200:
                        done.set()

                live.on("pong")(lambda _msg: ponged.set())

                started = time.monotonic()
                for n in range(200):  # 200 KB: many times what a pipe holds
                    server.send_event("tick", n=n, pad="x" * 1000)
                elapsed = time.monotonic() - started

                assert elapsed < 5, "the server waited on a pipe nobody reads"
                assert dead not in server._subscribers
                # The client that is alive missed nothing, and is still served.
                assert done.wait(5)
                assert [m["n"] for m in got] == list(range(200))
                live.send_command("ping")
                assert ponged.wait(5)
        finally:
            os.remove(dead_path)
    assert f"dropped subscriber {dead}" in caplog.text


def test_a_slow_reader_still_gets_a_long_message_whole(pipe_dir):
    """Slow is not dead: the send waits for it, up to the timeout."""
    import os
    import threading
    import time

    name = f"t{os.getpid()}slow"
    pid = 900_600
    path = client_pipe_path(tool_pipe_path(name), pid)
    message = json.dumps({"event": "big", "data": "y" * 300_000})
    received: list[bytes] = []
    with ToolServer(name, description="stub", help_text="stub") as server:
        os.mkfifo(path)  # the client creates its own pipe
        server.subscribe(pid)

        def read_late():
            time.sleep(0.4)  # the pipe is full long before this
            with open(path, "rb") as f:
                received.append(f.readline())

        reader = threading.Thread(target=read_late)
        reader.start()
        try:
            server.send_message(message, pid)
            reader.join(10)
            assert pid in server._subscribers
            assert received == [(message + "\n").encode()]
        finally:
            os.remove(path)


def test_subscribing_twice_and_stray_unsubscribes_are_harmless(pipe_dir):
    import os

    name = f"t{os.getpid()}twice"
    pid = 900_700
    path = client_pipe_path(tool_pipe_path(name), pid)
    with ToolServer(name, description="stub", help_text="stub") as server:
        os.mkfifo(path)  # the client creates its own pipe
        try:
            server.subscribe(pid)
            first = server._subscribers[pid][1]
            server.subscribe(pid)  # a client that reconnected without unsubscribing
            assert server._subscribers[pid][1] != first
            with pytest.raises(OSError):
                os.fstat(first)  # the old pipe was closed, not leaked

            server.unsubscribe(pid)
            server.unsubscribe(pid)  # again: nothing to do
            # From a client the server dropped, or never knew: it must not
            # raise on the listener thread, which would stop the server.
            server.msg_handler_fn({"cmd": "unsubscribe", "pid": 424242}, 424242)
        finally:
            os.remove(path)
