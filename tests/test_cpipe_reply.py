"""
© 2025–2026, Stefan Webb. Some Rights Reserved.

Except where otherwise noted, this work is licensed under a
Creative Commons Attribution-ShareAlike 4.0 International License
https://creativecommons.org/licenses/by-sa/4.0/deed.en

`cpipe TOOL CMD` prints the answer to its command, not whichever event
arrives first. A server also broadcasts to every subscriber — `state_changed`
when it gets busy, transcripts, playback — and those reach cpipe too.

The tests run the real CLI against a stub ToolServer over real FIFOs.
"""

import json
import os
import threading
import time
from enum import Enum

import pytest

from named_pipes.app import cli
from named_pipes.interfaces import JOBS, NO_REPLY
from named_pipes.registry import INTERFACES
from named_pipes.tools.server import ToolServer


class State(Enum):
    IDLE = "idle"
    INFERRING = "inferring"
    EVALUATING = "evaluating"
    BUSY = "busy"
    ARMED = "armed"


class StubServer(ToolServer):
    """Answers like the bundled servers do: busy first, the answer after."""

    def __init__(self, name: str):
        super().__init__(name, description="stub", help_text="stub")
        self.texts: list[str] = []
        self._noise = threading.Event()

        @self.handler("chat_blocking")
        def _(msg, pid):
            def run():
                self.set_state(State.INFERRING)
                time.sleep(0.05)
                self.send_event("reply", pid, text="Paris.")
                self.set_state(State.IDLE)

            threading.Thread(target=run, daemon=True).start()

        @self.handler("chat")
        def _(msg, pid):
            def run():
                self.set_state(State.INFERRING)
                for chunk in ("Par", "is."):
                    time.sleep(0.02)
                    self.send_event("token", pid, text=chunk, done=False)
                self.send_event("token", pid, text="", done=True)
                self.set_state(State.IDLE)

            threading.Thread(target=run, daemon=True).start()

        @self.handler("model_info")  # the Ardy server answers this way
        def _(msg, pid):
            self.set_state(State.EVALUATING)
            self.set_state(State.IDLE)
            self.send_event("model_info", pid, name="stub-model")

        @self.handler("get_stats")
        def _(msg, pid):
            self.send_event("stats", pid, stats={"turns": 3})

        @self.handler("text")  # declared NO_REPLY by the tts interface
        def _(msg, pid):
            self.texts.append(msg.get("data", ""))

        @self.handler("greet")  # in no interface: a custom server's command
        def _(msg, pid):
            def run():
                self.set_state(State.BUSY)
                time.sleep(0.05)
                self.send_event("greeting", pid, message="Hello, Ada!")
                self.set_state(State.IDLE)

            threading.Thread(target=run, daemon=True).start()

        @self.handler("arm")  # in no interface, answered only by a new state
        def _(msg, pid):
            self.set_state(State.ARMED)

    def start_transcribing(self) -> None:
        """Broadcast transcript events, as a listening STT server does."""

        def run():
            while not self._noise.is_set():
                self.send_event("speech", text="hello there")
                time.sleep(0.002)

        threading.Thread(target=run, daemon=True).start()

    def close(self):
        self._noise.set()
        super().close()


@pytest.fixture
def server():
    with StubServer(f"t{os.getpid()}cpipe") as stub:
        stub.listen()
        yield stub


def cpipe(server, capsys, *argv) -> str:
    cli.main([server._tool_name, *argv])
    return capsys.readouterr().out.strip()


def test_blocking_chat_prints_the_reply_not_the_busy_state(server, capsys):
    assert cpipe(server, capsys, "chat_blocking") == "Paris."


def test_streamed_chat_prints_the_tokens(server, capsys):
    assert cpipe(server, capsys, "chat") == "Paris."


def test_a_command_that_sets_a_state_before_answering(server, capsys):
    assert cpipe(server, capsys, "model_info") == "stub-model"


def test_transcripts_being_broadcast_are_not_the_answer(server, capsys):
    server.start_transcribing()
    for _ in range(5):
        assert cpipe(server, capsys, "get_stats") == '{"turns": 3}'


def test_stop_is_answered_by_the_state_change(server, capsys):
    assert cpipe(server, capsys, "stop") == "stopping"


def test_an_unanswered_command_does_not_wait(server, capsys):
    started = time.monotonic()
    assert cpipe(server, capsys, "text", "-d", "Hello") == ""
    assert time.monotonic() - started < 2  # the timeout is 5 s
    cli.main([server._tool_name, "ping"])  # the server has handled `text` by now
    assert server.texts == ["Hello"]


def test_a_failed_command_prints_the_error_and_exits_non_zero(server, capsys):
    argv = [server._tool_name, "get_interface", "-j", '{"name": "nope"}']
    assert _exit_status(argv) == 1
    assert capsys.readouterr().out.strip() == "unknown interface 'nope'"


def test_an_unknown_command_exits_non_zero(server, capsys):
    assert _exit_status([server._tool_name, "nope"]) == 1
    assert capsys.readouterr().out.strip() == "unknown command 'nope'"


def test_a_failed_stream_exits_non_zero(server, capsys):
    @server.handler("chat")  # the chat server: error, then the sentinel
    def _(msg, pid):
        server.send_event("token", pid, text="Par", done=False)
        server.send_event("error", pid, message="out of memory")
        server.send_event("token", pid, text="", done=True)

    assert _exit_status([server._tool_name, "chat"]) == 1
    assert "out of memory" in capsys.readouterr().out


# ---------------------------------------------------------------------------
# An answer with one field: text as it is, anything else as JSON
# ---------------------------------------------------------------------------


def test_a_list_answer_is_json(server, capsys):
    out = cpipe(server, capsys, "list_interfaces")
    assert out == '["base"]'
    assert json.loads(out) == ["base"]


def test_an_object_answer_is_json(server, capsys):
    assert json.loads(cpipe(server, capsys, "get_stats")) == {"turns": 3}


def test_true_false_and_none_answers_are_json(server, capsys):
    @server.handler("is_speaking")
    def _(msg, pid):
        server.send_event("is_speaking", pid, speaking=False)

    @server.handler("get_device")
    def _(msg, pid):
        server.send_event("device", pid, device=None)

    assert cpipe(server, capsys, "is_speaking") == "false"
    assert cpipe(server, capsys, "get_device") == "null"


def test_a_text_answer_is_not_quoted(server, capsys):
    assert cpipe(server, capsys, "get_description") == "stub"


def test_custom_command_prints_its_answer_not_the_busy_state(server, capsys):
    assert cpipe(server, capsys, "greet") == "Hello, Ada!"


def test_custom_command_answered_only_by_a_state_change(server, capsys):
    assert cpipe(server, capsys, "arm", "--timeout", "0.3") == "armed"


def test_no_answer_at_all_still_times_out(server, capsys):
    server.handler("mute")(lambda msg, pid: None)
    with pytest.raises(SystemExit) as exit_info:
        cli.main([server._tool_name, "mute", "--timeout", "0.2"])
    assert exit_info.value.code == 1
    assert "timed out" in capsys.readouterr().err


def test_every_bundled_command_declares_its_reply():
    # A command that starts a job is answered with an event of the jobs interface.
    jobs = {e.name for e in JOBS.events}
    for interface in INTERFACES.values():
        events = {e.name for e in interface.events} | {"state_changed"} | jobs
        for command in interface.commands:
            where = f"{interface.name}.{command.name}"
            assert command.reply is not None, where
            assert command.reply == NO_REPLY or command.reply in events, where


def test_reply_lookup():
    assert cli._reply_event("chat_blocking") == "reply"
    assert cli._reply_event("PING") == "pong"  # commands are case-insensitive
    assert cli._reply_event("text") == NO_REPLY
    assert cli._reply_event("greet") is None


# ---------------------------------------------------------------------------
# Errors a user can act on are messages and an exit status, not tracebacks
# ---------------------------------------------------------------------------


def _exit_status(argv) -> int:
    with pytest.raises(SystemExit) as exit_info:
        cli.main(argv)
    return exit_info.value.code


def test_a_server_that_is_not_running_is_reported(capsys):
    assert _exit_status([f"t{os.getpid()}absent", "ping"]) == 1
    assert "pipe not found" in capsys.readouterr().err


def test_invalid_json_for_a_server_config_is_reported(capsys):
    status = _exit_status(["--serve", "chat", "--chat-json", "{bad"])
    assert "invalid --chat-json value" in str(status)


def test_an_invalid_server_config_is_reported(capsys):
    assert _exit_status(["--serve", "chat", "--chat-json", '{"backend": "nope"}']) == 1
    assert "backend" in capsys.readouterr().err


def test_serving_a_name_that_is_taken_is_reported(server, capsys):
    config = json.dumps({"name": server._tool_name, "model": "none"})
    assert _exit_status(["--serve", "chat", "--chat-json", config]) == 1
    assert "already running" in capsys.readouterr().err
    cli.main([server._tool_name, "ping"])  # the server that had the name still does
    assert capsys.readouterr().out.strip() == "pong"


def test_a_stream_may_run_longer_than_the_timeout_while_it_keeps_coming(server, capsys):
    @server.handler("slow_stream")
    def _(msg, pid):
        def run():
            for chunk in "abcdefgh":
                time.sleep(0.1)
                server.send_event("token", pid, text=chunk, done=False)
            server.send_event("token", pid, text="", done=True)

        threading.Thread(target=run, daemon=True).start()

    # 0.8 s of stream against a 0.5 s timeout: each chunk renews the wait.
    assert cpipe(server, capsys, "slow_stream", "--timeout", "0.5") == "abcdefgh"


def test_a_stream_that_stops_coming_times_out(server, capsys):
    @server.handler("stalled_stream")
    def _(msg, pid):
        server.send_event("token", pid, text="a", done=False)

    assert _exit_status([server._tool_name, "stalled_stream", "--timeout", "0.3"]) == 1
    assert "timed out" in capsys.readouterr().err


def test_listing_shows_only_tool_pipes_in_the_directory(tmp_path, capsys):
    os.mkfifo(tmp_path / "tool-orphan")
    os.mkfifo(tmp_path / "someone-elses")
    cli.main(["--list", str(tmp_path)])
    out = capsys.readouterr().out
    assert "tool-orphan" in out and "someone-elses" not in out
    cli.main(["--clear", str(tmp_path)])
    assert sorted(os.listdir(tmp_path)) == ["someone-elses"]
