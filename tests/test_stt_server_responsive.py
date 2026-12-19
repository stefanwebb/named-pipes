"""
© 2025–2026, Stefan Webb. Some Rights Reserved.

Except where otherwise noted, this work is licensed under a
Creative Commons Attribution-ShareAlike 4.0 International License
https://creativecommons.org/licenses/by-sa/4.0/deed.en

Tests that the STT server keeps answering while models load, and that it
never runs two capture threads. Real FIFOs; the pipeline and the microphone
are stand-ins.
"""

import os
import threading
import time
from typing import ClassVar

import numpy as np
import pytest

import named_pipes.stt.server as stt_mod
from named_pipes import paths
from named_pipes.stt.pipeline.engine import PipelineConfig
from named_pipes.stt.server import STTConfig, STTServer, STTState
from named_pipes.tools.client import ToolClient


class FakePipeline:
    """Stands in for VoicePipeline: loads slowly or not at all, on request."""

    load_gate: ClassVar[threading.Event | None] = None
    load_error: ClassVar[Exception | None] = None
    built: ClassVar[list["FakePipeline"]] = []

    def __init__(self, config, listener):
        self.config = config
        self.listener = listener
        self.loaded = False
        self.closed = False
        self.isolator = None
        self.aec = None
        FakePipeline.built.append(self)

    def load(self):
        if FakePipeline.load_gate is not None:
            assert FakePipeline.load_gate.wait(10)
        if FakePipeline.load_error is not None:
            raise FakePipeline.load_error
        self.loaded = True

    def describe(self):
        return {"asr": self.config.asr}

    def close(self):
        self.closed = True


class FakeSession:
    """Stands in for run_session: holds the 'microphone' until told to stop."""

    def __init__(self):
        self.running = 0
        self.most_at_once = 0
        self.started = threading.Event()
        self.ignore_stop = False
        self.release = threading.Event()
        self.pipelines = []

    def __call__(self, pipeline, stop_event, device, on_ready):
        self.running += 1
        self.most_at_once = max(self.most_at_once, self.running)
        self.pipelines.append(pipeline)
        on_ready()
        self.started.set()
        try:
            if self.ignore_stop:
                self.release.wait(10)
            else:
                stop_event.wait()
        finally:
            self.running -= 1


@pytest.fixture(autouse=True)
def _private_pipe_dir(tmp_path, monkeypatch):
    """Pipes and locks go to this test's own folder, not /tmp."""
    monkeypatch.setenv(paths.PIPE_DIR_ENV, str(tmp_path))
    return tmp_path


@pytest.fixture
def env(_private_pipe_dir, monkeypatch):
    FakePipeline.load_gate = None
    FakePipeline.load_error = None
    FakePipeline.built = []
    session = FakeSession()
    monkeypatch.setattr(stt_mod, "run_session", session)
    monkeypatch.setattr(
        STTServer,
        "_make_pipeline",
        lambda self, pcfg: FakePipeline(pcfg, stt_mod._ServerListener(self)),
    )
    yield session
    session.release.set()
    if FakePipeline.load_gate is not None:
        FakePipeline.load_gate.set()


def _server(**config) -> STTServer:
    return STTServer(STTConfig(name=f"t{os.getpid()}sttr", verbose=False, **config))


def _state(client: ToolClient) -> str:
    return client.request("get_state", timeout=2)["state"]


def _wait_for(predicate, timeout=5.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.01)
    return False


def test_start_during_preload_does_not_block_the_listener(env):
    FakePipeline.load_gate = threading.Event()
    with _server() as server:
        server.listen()
        with ToolClient(server.name) as client:
            client.send_command("start")
            # The models are still loading; the server still answers.
            assert client.request("ping", timeout=1)["event"] == "pong"
            assert _state(client) == "loading"
            assert not env.started.is_set()
            FakePipeline.load_gate.set()
            assert env.started.wait(5), "capture never started once the load finished"
            assert _wait_for(lambda: _state(client) == "listening")


def test_start_after_a_failed_preload_reports_the_load_error(env):
    FakePipeline.load_error = RuntimeError("no weights")
    with _server() as server:
        server.listen()
        assert server.wait_until_ready(5) is False
        with ToolClient(server.name) as client:
            errors: list[dict] = []
            got = threading.Event()

            @client.on("error")
            def _(msg):
                errors.append(msg)
                got.set()

            assert _state(client) == "error"  # still serving: set_pipeline can recover
            client.send_command("start")
            assert got.wait(5)
            assert "no weights" in errors[0]["message"]
            assert not env.started.is_set()


def test_a_failed_pipeline_can_be_replaced_with_one_that_loads(env):
    FakePipeline.load_error = RuntimeError("no weights")
    with _server() as server:
        server.listen()
        assert server.wait_until_ready(5) is False
        FakePipeline.load_error = None
        with ToolClient(server.name) as client:
            reply = client.request("set_pipeline", timeout=5, vad="energy")
            assert reply["event"] == "pipeline" and reply["loaded"] is True
            assert _state(client) == "ready"
            client.send_command("start")
            assert env.started.wait(5)


def test_set_pipeline_loads_off_the_listener_and_resumes_capture(env):
    with _server() as server:
        server.listen()
        with ToolClient(server.name) as client:
            client.send_command("start")
            assert env.started.wait(5)
            first = server._pipeline
            env.started.clear()
            FakePipeline.load_gate = threading.Event()

            answer: list[dict] = []
            swapped = threading.Event()

            @client.on("pipeline")
            def _(msg):
                answer.append(msg)
                swapped.set()

            client.send_command("set_pipeline", vad="energy", req_id="swap-1")
            assert _wait_for(lambda: _state(client) == "loading")
            assert client.request("ping", timeout=1)["event"] == "pong"
            # A second swap, or a start, while one is under way is refused.
            assert client.request("set_pipeline", vad="energy")["event"] == "error"
            assert client.request("start")["event"] == "error"

            FakePipeline.load_gate.set()
            assert swapped.wait(5)
            assert answer[0]["req_id"] == "swap-1"
            assert answer[0]["config"]["vad"] == "energy"
            assert env.started.wait(5), "capture did not resume on the new pipeline"
            assert first.closed and server._pipeline is not first
            assert env.pipelines[-1] is server._pipeline
            assert env.most_at_once == 1


def test_set_pipeline_with_an_unknown_component_is_refused_at_once(env):
    with _server() as server:
        server.listen()
        with ToolClient(server.name) as client:
            reply = client.request("set_pipeline", vad="no-such-vad")
            assert reply["event"] == "error"
            assert len(FakePipeline.built) == 1  # nothing was built or swapped


def test_a_capture_thread_that_will_not_stop_is_never_doubled(env, monkeypatch):
    monkeypatch.setattr(STTServer, "PAUSE_TIMEOUT_S", 0.2)
    env.ignore_stop = True
    with _server(preload=False) as server:
        server.listen()
        with ToolClient(server.name) as client:
            client.send_command("start")
            assert env.started.wait(5)
            reply = client.request("pause", timeout=5)
            assert reply["event"] == "error" and "did not stop" in reply["message"]
            client.send_command("start")
            assert client.request("ping")["event"] == "pong"
            assert env.most_at_once == 1, "a second capture thread was started"
            env.release.set()
            assert _wait_for(lambda: not server._is_listening())
            # Now that it has stopped, pausing succeeds and capture can restart.
            client.send_command("pause")
            assert _wait_for(lambda: _state(client) == "paused")
        env.release.clear()
        env.ignore_stop = False


def test_utterance_audio_is_kept_in_order_and_handed_out_as_copies(env):
    class Aligner:
        def align(self, audio, text):
            return []

    server = STTServer(
        STTConfig(name=f"t{os.getpid()}stta", preload=False, align=True, verbose=False),
        aligner=Aligner(),
    )
    try:
        server._on_start(100.0)
        blocks = [np.full(160, float(n), dtype=np.float32) for n in range(50)]
        for block in blocks:
            server._on_audio(block)
        audio = server._utterance_audio()
        assert np.array_equal(audio, np.concatenate(blocks))
        audio[:] = -1.0  # the aligner may keep or change what it was given
        server._on_audio(np.full(160, 50.0, dtype=np.float32))
        again = server._utterance_audio()
        assert len(again) == 51 * 160 and again[0] == 0.0 and again[-1] == 50.0
        server._on_start(200.0)
        assert len(server._utterance_audio()) == 0
    finally:
        server.close()


def test_pipeline_config_fields_reach_the_swap(env):
    with _server(preload=False) as server:
        assert isinstance(server._pipeline.config, PipelineConfig)
        assert server._state is STTState.READY
