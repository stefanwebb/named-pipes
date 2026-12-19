"""Unit tests for the Voxtral STTServer.

stream_transcribe is stubbed so tests need no mic or model. The worker starts
lazily on the `start` command, so tests call the start handler directly, then
drive the captured callbacks.
"""

import json
import threading
import time

import pytest

import named_pipes.stt.server as stt_mod
from named_pipes.paths import tool_pipe_path
from named_pipes.pipes.text import Role, TextNamedPipe
from named_pipes.stt import STTConfig, STTServer


class _StubRunSession:
    """Stand-in for named_pipes.stt.server.run_session.

    Captures the pipeline's listener callbacks and blocks until stop_event is
    set, so no microphone or model is needed.
    """

    def __init__(self):
        self.pipeline = None
        self.on_token = None
        self.on_start = None
        self.on_end = None
        self.on_audio = None
        self.stop_event = None
        self.entered = threading.Event()

    def __call__(self, pipeline, stop_event, device, on_ready):
        self.pipeline = pipeline
        listener = pipeline.listener
        self.on_token = listener.on_token
        self.on_start = listener.on_speech_start
        self.on_end = lambda: listener.on_speech_end({})
        self.on_audio = listener.on_audio
        self.stop_event = stop_event
        self.entered.set()
        stop_event.wait()


@pytest.fixture
def stub(tmp_path, monkeypatch):
    monkeypatch.setenv("NAMED_PIPES_DIR", str(tmp_path))  # a private pipe directory
    stub = _StubRunSession()
    monkeypatch.setattr(stt_mod, "run_session", stub)
    return stub


class _TestClient(TextNamedPipe):
    def msg_handler_fn(self, msg: dict, pid: int | None):
        pass


def _collect_messages(path: str, count: int, timeout: float = 2.0) -> list[dict]:
    client = _TestClient(path, Role.CLIENT)
    client.send_message(json.dumps({"pid": client._pid, "cmd": "subscribe"}))

    collected: list[dict] = []
    deadline = time.monotonic() + timeout

    def reader():
        while len(collected) < count and time.monotonic() < deadline:
            try:
                msg = client.recv_message()
            except Exception:
                return
            if msg.get("event") == "subscribed":
                continue
            collected.append(msg)

    t = threading.Thread(target=reader, daemon=True)
    t.start()
    t.join(timeout=timeout + 0.5)
    client.close()
    return collected


def test_start_command_starts_worker_with_callbacks(stub):
    pipe = STTServer(STTConfig(name="stt-test", preload=False))
    try:
        pipe._handle_start({}, None)
        assert stub.entered.wait(timeout=2.0), "worker thread never started"
        assert callable(stub.on_token)
        assert callable(stub.on_start)
        assert callable(stub.on_end)
        assert isinstance(stub.stop_event, threading.Event)
    finally:
        pipe.close()


def test_on_token_broadcasts_token_and_speech(stub):
    with STTServer(STTConfig(name="stt-test", preload=False)) as pipe:
        pipe.listen()
        pipe._handle_start({}, None)
        assert stub.entered.wait(timeout=2.0)
        # Begin an utterance so _current_text is reset.
        pipe._on_start(1000.0)

        collected: list[dict] = []
        done = threading.Event()

        def run():
            collected.extend(_collect_messages(tool_pipe_path("stt-test"), count=2))
            done.set()

        reader = threading.Thread(target=run, daemon=True)
        reader.start()
        time.sleep(0.2)
        stub.on_token("hello")
        done.wait(timeout=2.0)

        events = {(m["event"], m.get("text")) for m in collected}
        assert ("token", "hello") in events
        assert ("speech", "hello") in events


def test_on_speaking_events_broadcast_speech_start_end(stub):
    with STTServer(STTConfig(name="stt-test", preload=False)) as pipe:
        pipe.listen()
        pipe._handle_start({}, None)
        assert stub.entered.wait(timeout=2.0)

        collected: list[dict] = []
        done = threading.Event()

        def run():
            collected.extend(_collect_messages(tool_pipe_path("stt-test"), count=4))
            done.set()

        reader = threading.Thread(target=run, daemon=True)
        reader.start()
        time.sleep(0.2)
        stub.on_start(1000.0)
        stub.on_end()
        done.wait(timeout=2.0)

        speech_events = [
            m for m in collected if m.get("event") in ("speech_start", "speech_end")
        ]
        assert {"event": "speech_start"} in speech_events
        assert {"event": "speech_end"} in speech_events


def test_close_sets_stop_event_and_joins_worker(stub):
    pipe = STTServer(STTConfig(name="stt-test", preload=False))
    pipe._handle_start({}, None)
    assert stub.entered.wait(timeout=2.0)
    pipe.close()
    assert stub.stop_event.is_set()
    assert not pipe._worker.is_alive()


def test_speech_end_carries_the_final_text(stub):
    with STTServer(STTConfig(name="stt-test", preload=False, verbose=False)) as pipe:
        pipe.listen()
        pipe._handle_start({}, None)
        assert stub.entered.wait(timeout=2.0)

        collected: list[dict] = []
        done = threading.Event()

        def run():
            collected.extend(_collect_messages(tool_pipe_path("stt-test"), count=5))
            done.set()

        threading.Thread(target=run, daemon=True).start()
        time.sleep(0.2)
        stub.on_start(1000.0)
        stub.on_token("hello")
        stub.pipeline.listener.on_speech_end({"text": "hello", "reason": "silence"})
        done.wait(timeout=2.0)

        ends = [m for m in collected if m.get("event") == "speech_end"]
        assert ends == [{"event": "speech_end", "text": "hello", "reason": "silence"}]
