"""
© 2025–2026, Stefan Webb. Some Rights Reserved.

Except where otherwise noted, this work is licensed under a
Creative Commons Attribution-ShareAlike 4.0 International License
https://creativecommons.org/licenses/by-sa/4.0/deed.en

Tests that a server survives what arrives on its pipe, over real FIFOs:
malformed messages, handlers that raise, senders that stop half-way, a second
server of the same name, and other programs' pipes in the same directory.
"""

import json
import os
import stat
import subprocess
import threading
import time

import pytest

from named_pipes import paths, utils
from named_pipes.errors import (
    InvalidToolNameError,
    NotAPipeError,
    ServerAlreadyRunningError,
    ServerNotFoundError,
    ServerNotRespondingError,
)
from named_pipes.pipes.data import DataNamedPipe
from named_pipes.pipes.text import Role
from named_pipes.tools.client import ToolClient
from named_pipes.tools.server import ToolServer


def _name(tag: str) -> str:
    return f"t{os.getpid()}{tag}"


def _raw_send(name: str, data: bytes) -> None:
    """Write *data* to the server's pipe the way any process could."""
    fd = os.open(paths.tool_pipe_path(name), os.O_WRONLY | os.O_NONBLOCK)
    try:
        os.write(fd, data)
    finally:
        os.close(fd)


def _ping(client: ToolClient, timeout: float = 5.0) -> bool:
    reply = client.request("ping", timeout=timeout)
    return reply is not None and reply["event"] == "pong"


@pytest.fixture(autouse=True)
def _private_pipe_dir(tmp_path, monkeypatch):
    """Pipes and locks go to this test's own folder, not /tmp."""
    monkeypatch.setenv(paths.PIPE_DIR_ENV, str(tmp_path))
    return tmp_path


@pytest.fixture
def server(_private_pipe_dir):
    with ToolServer(_name("robust"), description="stub", help_text="stub") as srv:
        srv.listen()
        yield srv


# ---------------------------------------------------------------------------
# What arrives on the pipe
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "line",
    [
        b"[1]\n",  # valid JSON, not an object
        b'"text"\n',
        b"42\n",
        b"{not json}\n",
        b"\xff\xfe\n",  # not UTF-8
        b'{"cmd": 5}\n',  # cmd is not a string
        b'{"pid": 1}\n',  # no cmd
        b'{"cmd": "subscribe", "pid": "a/b"}\n',  # pid is not a pid
        b'{"cmd": "subscribe", "pid": true}\n',
        b'{"cmd": "subscribe", "pid": 987654321}\n',  # no such client pipe
        b'{"cmd": "subscribe"}\n',
        b'{"cmd": "get_interface", "name": ["unhashable"]}\n',
    ],
)
def test_a_bad_message_does_not_stop_the_server(server, line):
    _raw_send(server.name, line)
    with ToolClient(server.name) as client:
        assert _ping(client)


def test_no_pipe_is_created_for_a_subscriber_that_does_not_exist(server):
    _raw_send(server.name, b'{"cmd": "subscribe"}\n')
    _raw_send(server.name, b'{"cmd": "subscribe", "pid": 987654321}\n')
    with ToolClient(server.name) as client:
        assert _ping(client)
    folder = os.path.dirname(server.pipe_path)
    stray = [f for f in os.listdir(folder) if f.startswith(f"tool-{server.name}-")]
    assert stray == []


def test_a_handler_that_raises_is_reported_and_the_server_carries_on(server):
    @server.handler("boom")
    def _boom(msg, pid):
        raise ValueError("handler bug")

    with ToolClient(server.name) as client:
        reply = client.request("boom")
        assert reply["event"] == "error"
        assert reply["cmd"] == "boom"
        assert "ValueError: handler bug" in reply["message"]
        assert _ping(client)


def test_a_line_without_a_newline_does_not_block_shutdown():
    name = _name("partial")
    server = ToolServer(name, description="stub", help_text="stub")
    server.listen()
    _raw_send(name, b'{"cmd": "pi')  # the sender died half-way through
    time.sleep(0.2)
    closer = threading.Thread(target=server.close, daemon=True)
    closer.start()
    closer.join(5)
    assert not closer.is_alive(), "close() is stuck behind a partial line"


def test_a_message_sent_in_pieces_is_put_back_together(server):
    seen: list[dict] = []
    got = threading.Event()

    @server.handler("note")
    def _note(msg, pid):
        seen.append(msg)
        got.set()

    _raw_send(server.name, b'{"cmd": "no')
    time.sleep(0.1)
    _raw_send(server.name, b'te", "text": "h\xc3')  # split inside a UTF-8 character
    time.sleep(0.1)
    _raw_send(server.name, b'\xa9"}\n')
    assert got.wait(5)
    assert seen[0]["text"] == "hé"


def test_an_answer_to_a_message_without_a_sender_reaches_nobody(server):
    with ToolClient(server.name) as bystander:
        seen: list[dict] = []
        bystander.on_any(seen.append)
        _raw_send(server.name, b'{"cmd": "nope"}\n')
        _raw_send(server.name, b'{"cmd": "ping"}\n')
        assert _ping(bystander)  # both were handled before this one
        assert [m["event"] for m in seen] == ["pong"]


# ---------------------------------------------------------------------------
# Requests and replies
# ---------------------------------------------------------------------------


def test_req_id_is_echoed_so_a_reply_can_be_told_from_a_broadcast(server):
    with ToolClient(server.name) as client:
        server.broadcast("noise")
        reply = client.request("get_description")
        assert reply["event"] == "description"
        assert reply["description"] == "stub"
        assert reply["req_id"].startswith(f"{os.getpid()}-")


def test_request_returns_none_when_nothing_answers(server):
    @server.handler("silent")
    def _silent(msg, pid):
        pass

    with ToolClient(server.name) as client:
        assert client.request("silent", timeout=0.2) is None
        assert _ping(client)


def test_on_any_sees_every_event_after_its_own_handler(server):
    order: list[str] = []
    with ToolClient(server.name) as client:
        client.on("pong")(lambda msg: order.append("on"))
        client.on_any(lambda msg: order.append(f"any:{msg['event']}"))
        assert _ping(client)
    assert order == ["on", "any:pong"]


# ---------------------------------------------------------------------------
# Who may serve, and under what name
# ---------------------------------------------------------------------------


def test_a_second_server_with_the_same_name_is_refused(server):
    with pytest.raises(ServerAlreadyRunningError):
        ToolServer(server.name, description="second", help_text="stub")
    # The refusal left the first server's pipe alone.
    with ToolClient(server.name) as client:
        assert client.request("get_description")["description"] == "stub"


def test_the_name_is_free_again_once_the_server_has_closed():
    name = _name("again")
    for description in ("first", "second"):
        with ToolServer(name, description=description, help_text="stub") as srv:
            srv.listen()
            with ToolClient(name) as client:
                assert client.request("get_description")["description"] == description
    assert not os.path.exists(paths.tool_pipe_path(name))
    assert not os.path.exists(paths.lock_path(name))


def test_a_server_restarts_while_a_client_still_holds_the_old_pipe():
    """A crashed server's clients keep its pipe open; that must not block it."""
    name = _name("restart")
    first = ToolServer(name, description="first", help_text="stub")
    first.listen()
    client = ToolClient(name)  # never closed while the server restarts
    try:
        first.close()
        with ToolServer(name, description="second", help_text="stub") as second:
            second.listen()
            with ToolClient(name) as fresh:
                assert fresh.request("get_description")["description"] == "second"
    finally:
        client.close()


@pytest.mark.parametrize(
    "name", ["", "a/b", "../x", "has space", "gpt-4", "x-123", "-x"]
)
def test_names_that_cannot_be_served_are_rejected(name):
    with pytest.raises(InvalidToolNameError):
        ToolServer(name, description="stub", help_text="stub")


@pytest.mark.parametrize("name", ["chat", "gpt4", "gpt-4o", "stt-test", "a.b_c", "v2"])
def test_ordinary_names_are_accepted(name):
    assert paths.validate_tool_name(name) == name
    assert paths.tool_name_from_path(paths.tool_pipe_path(name)) == name


def test_a_clients_pipe_is_not_mistaken_for_a_server():
    assert paths.tool_name_from_path("/tmp/tool-chat-4242") is None
    assert paths.tool_name_from_path("/tmp/other") is None


def test_a_missing_server_raises_instead_of_exiting():
    with pytest.raises(ServerNotFoundError) as info:
        ToolClient(_name("absent"))
    assert isinstance(info.value, ConnectionError)
    # Nothing was left behind for the server that is not there.
    assert not os.path.exists(
        paths.client_pipe_path(paths.tool_pipe_path(_name("absent")), os.getpid())
    )


def test_a_server_that_never_answers_fails_the_context_manager(monkeypatch):
    name = _name("deaf")
    monkeypatch.setattr(ToolClient, "SUBSCRIBE_TIMEOUT_S", 0.2)
    with ToolServer(name, description="stub", help_text="stub"):  # not listening
        with pytest.raises(ServerNotRespondingError), ToolClient(name):
            pass
        assert not os.path.exists(
            paths.client_pipe_path(paths.tool_pipe_path(name), os.getpid())
        )


# ---------------------------------------------------------------------------
# The directory is shared with other users and other programs
# ---------------------------------------------------------------------------


def test_pipes_are_created_for_this_user_only(server):
    assert stat.S_IMODE(os.stat(server.pipe_path).st_mode) == 0o600
    with ToolClient(server.name) as client:
        mode = os.stat(paths.client_pipe_path(server.pipe_path, client._pid)).st_mode
        assert stat.S_IMODE(mode) == 0o600


def test_a_regular_file_is_not_used_as_a_pipe(tmp_path):
    path = tmp_path / "tool-notapipe"
    path.write_text("precious")
    with pytest.raises(NotAPipeError):
        utils.ensure_pipe(str(path))
    utils.remove_pipe(str(path))  # nor removed as one
    assert path.read_text() == "precious"


def test_a_symlink_is_not_used_as_a_pipe(tmp_path):
    target = tmp_path / "victim"
    target.write_text("precious")
    link = tmp_path / "tool-link"
    link.symlink_to(target)
    with pytest.raises(NotAPipeError):
        utils.ensure_pipe(str(link))
    assert target.read_text() == "precious"


def test_scanning_leaves_other_programs_pipes_alone(tmp_path):
    """A read-only reader sees end-of-file if anything opens and closes the
    write end, which is how the scan probes a pipe."""
    other = tmp_path / "queue"
    os.mkfifo(other)
    nested = tmp_path / "sub"
    nested.mkdir()
    os.mkfifo(nested / "tool-nested")  # not at the top: not ours either
    ours = tmp_path / "tool-ours"
    os.mkfifo(ours)
    reader = subprocess.Popen(["cat", str(other)], stdout=subprocess.DEVNULL)
    try:
        time.sleep(0.2)
        result = utils.scan_pipes(str(tmp_path))
        time.sleep(0.3)
        assert reader.poll() is None, "the scan disturbed a pipe that is not ours"
        assert result == {"connected": [], "orphaned": [str(ours)]}
        assert utils.list_fifos(str(tmp_path), prefix="") == [str(other), str(ours)]
    finally:
        reader.kill()
        reader.wait()


def test_pipe_directory_can_be_moved(tmp_path, monkeypatch):
    monkeypatch.setenv(paths.PIPE_DIR_ENV, str(tmp_path))
    with ToolServer("moved", description="stub", help_text="stub") as srv:
        srv.listen()
        assert srv.pipe_path == str(tmp_path / "tool-moved")
        with ToolClient("moved") as client:
            assert _ping(client)
        assert utils.scan_pipes()["connected"] == [
            {"path": str(tmp_path / "tool-moved"), "pids": []}
        ]


def test_pids_are_reported_for_an_open_pipe(server):
    assert os.getpid() in utils.get_pids_for_pipe(server.pipe_path)


# ---------------------------------------------------------------------------
# The binary transport
# ---------------------------------------------------------------------------


class _Collector(DataNamedPipe):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.frames: list[bytes] = []
        self.arrived = threading.Condition()

    def data_handler_fn(self, data, pid):
        with self.arrived:
            self.frames.append(data)
            self.arrived.notify_all()

    def wait_for(self, count: int, timeout: float = 5.0) -> bool:
        with self.arrived:
            return self.arrived.wait_for(lambda: len(self.frames) >= count, timeout)


def test_a_data_client_can_subscribe_again_after_unsubscribing(tmp_path):
    name = str(tmp_path / "data")
    with (
        _Collector(name, Role.SERVER) as server,
        _Collector(name, Role.CLIENT) as client,
    ):
        client.listen_data()
        server.subscribe(client._pid)
        server.send_data(b"one")
        assert client.wait_for(1)
        server.unsubscribe(client._pid)
        assert os.path.exists(f"{name}-{client._pid}"), "the pipe is the client's"
        server.subscribe(client._pid)
        server.send_data(b"two")
        assert client.wait_for(2)
        assert client.frames == [b"one", b"two"]


def test_an_absurd_frame_length_is_refused_not_allocated(tmp_path, caplog):
    name = str(tmp_path / "data")
    with _Collector(name, Role.SERVER) as server:
        done = server.listen_data()
        fd = os.open(name, os.O_WRONLY | os.O_NONBLOCK)
        try:
            os.write(fd, (1234).to_bytes(4, "big") + (0xFFFFFFFF).to_bytes(4, "big"))
        finally:
            os.close(fd)
        assert done.wait(5), "the listener is waiting for 4 GiB that will not come"
    assert server.frames == []
    assert "exceeds" in caplog.text


def test_a_data_handler_that_raises_does_not_stop_the_listener(tmp_path):
    name = str(tmp_path / "data")

    class Fragile(_Collector):
        def data_handler_fn(self, data, pid):
            if data == b"bad":
                raise ValueError("handler bug")
            super().data_handler_fn(data, pid)

    with Fragile(name, Role.SERVER) as server, _Collector(name, Role.CLIENT) as client:
        server.listen_data()
        client.send_data(b"bad")
        client.send_data(b"good")
        assert server.wait_for(1)
        assert server.frames == [b"good"]


def test_json_lines_stay_ascii_on_the_wire(server):
    """Senders escape non-ASCII, so a write can never split a character; the
    receiver copes with raw UTF-8 all the same (see the pieces test above)."""
    with ToolClient(server.name) as client:
        echoed: list[dict] = []
        got = threading.Event()

        @server.handler("echo")
        def _echo(msg, pid):
            server.reply(pid, "echoed", text=msg["text"])

        @client.on("echoed")
        def _(msg):
            echoed.append(msg)
            got.set()

        client.send_command("echo", text="naïve 日本語")
        assert got.wait(5)
        assert echoed[0]["text"] == "naïve 日本語"
        assert json.dumps({"text": "é"}).isascii()


def test_a_killed_servers_lock_file_is_cleaned_up_by_the_next_server(
    tmp_path, monkeypatch
):
    monkeypatch.setenv(paths.PIPE_DIR_ENV, str(tmp_path))
    stale = tmp_path / "tool-killed.lock"
    stale.write_text("4242\n")  # the kernel dropped the lock when it died
    with ToolServer("live", description="stub", help_text="stub"):
        assert not stale.exists()
        # A lock that is held is left alone, by the scan and by --clear.
        assert utils.remove_stale_locks(str(tmp_path)) == []
        assert utils.server_is_running("live")
    assert not utils.server_is_running("live")
    assert sorted(os.listdir(tmp_path)) == []
