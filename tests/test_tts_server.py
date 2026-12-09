"""End-to-end TTSServer tests over real FIFOs, using the test-tone backend.

No model, no audio device: speakers are off (``play_audio=False``).
"""

import base64
import itertools
import threading
import time

import numpy as np
import pytest

from named_pipes.tools.client import ToolClient
from named_pipes.tts.backends.base import TTSBackend
from named_pipes.tts.catalog import resolve_model
from named_pipes.tts.server import TTSConfig, TTSServer, TTSState

_names = itertools.count()


@pytest.fixture(autouse=True)
def _tmp_voice_cache(tmp_path, monkeypatch):
    monkeypatch.setattr("named_pipes.tts.backends.base.VOICE_CACHE_DIR", tmp_path)


class _Collector(ToolClient):
    def __init__(self, name):
        super().__init__(name)
        self.events: list[dict] = []
        self._cond = threading.Condition()

    def msg_handler_fn(self, msg, pid):
        if msg.get("event") == "subscribed":
            self._subscribed.set()
            return
        with self._cond:
            self.events.append(msg)
            self._cond.notify_all()

    def wait_for(self, event, timeout=5.0, **match):
        deadline = time.monotonic() + timeout
        with self._cond:
            while True:
                for m in self.events:
                    if m.get("event") == event and all(
                        m.get(k) == v for k, v in match.items()
                    ):
                        return m
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise AssertionError(
                        f"no {event} {match} in {[e.get('event') for e in self.events]}"
                    )
                self._cond.wait(remaining)

    def names(self):
        return [e.get("event") for e in self.events]


def _server(**overrides):
    name = f"tts-test{next(_names)}"
    cfg = {"name": name, "model": "sine", "play_audio": False, "verbose": False}
    cfg.update(overrides)
    server = TTSServer(TTSConfig(**cfg))
    server.listen()
    assert server.wait_until_ready(10)
    return server, name


@pytest.fixture
def server():
    s, name = _server()
    yield s, name
    s.stop()
    s.close()


def test_model_loads_and_runs_on_one_owner_thread(server):
    s, name = server
    with _Collector(name) as c:
        c.send_command("speak", data="hello there world")
        c.wait_for("tts_metrics")
    backend = s._backend
    assert backend.load_thread is not None
    assert backend.synth_threads == {backend.load_thread}
    assert backend.load_thread == s.worker.owner_ident
    assert backend.load_thread != threading.get_ident()


def test_text_flush_speaks_and_reports_metrics(server):
    _, name = server
    with _Collector(name) as c:
        for tok in [
            "Hello",
            "there,",
            "my",
            "good",
            "friend,",
            "how",
            "are",
            "you",
            "today?",
        ]:
            c.send_command("text", data=tok + " ")
        c.send_command("flush")
        start = c.wait_for("speech_start")
        end = c.wait_for("speech_end")
        metrics = c.wait_for("tts_metrics")
    assert start["utterance_id"] == end["utterance_id"] == metrics["utterance_id"]
    assert end["interrupted"] is False
    assert metrics["segments"] >= 1 and metrics["audio_s"] > 0
    assert metrics["ttfa_ms"] is not None


def test_pcm_output_events(server):
    _, name = server
    with _Collector(name) as c:
        c.send_command("set_output", pcm=True)
        assert c.wait_for("output")["pcm"] is True
        c.send_command("speak", data="one two three", id="pcm-1")
        c.wait_for("tts_metrics", utterance_id="pcm-1")
        audio = [e for e in c.events if e["event"] == "audio"]
    assert len(audio) == 3
    pcm = np.frombuffer(base64.b64decode(audio[0]["data"]), dtype="<i2")
    assert audio[0]["format"] == "s16le" and audio[0]["sample_rate"] == 24_000
    assert pcm.size > 0 and np.abs(pcm).max() > 0


def test_set_voice_and_list_voices(server):
    _, name = server
    with _Collector(name) as c:
        c.send_command("set_voice", voice="high", lang="en", speed=1.5)
        v = c.wait_for("voice")
        c.send_command("list_voices")
        voices = c.wait_for("voices")
    assert (v["voice"], v["lang"], v["speed"]) == ("high", "en", 1.5)
    assert {x["id"] for x in voices["voices"]} >= {"low", "mid", "high"}
    assert voices["current"] == "high"


def test_clone_voice(server, tmp_path):
    _, name = server
    wav = tmp_path / "ref.wav"
    wav.write_bytes(b"RIFF")
    with _Collector(name) as c:
        c.send_command("clone_voice", name="me", wav=str(wav))
        cloned = c.wait_for("voice_cloned")
        c.send_command("clone_voice", name="bad")
        err = c.wait_for("error")
    assert cloned["voice"] == {"id": "me", "lang": None, "cloned": True}
    assert "needs" in err["message"]


def test_config_reports_model_and_licence(server):
    _, name = server
    with _Collector(name) as c:
        c.send_command("get_config")
        cfg = c.wait_for("config")
        c.send_command("list_models")
        models = c.wait_for("models")
    assert cfg["model"] == "sine" and cfg["license"]
    assert "phonon" in {m["alias"] for m in models["models"]}


def test_cancel_interrupts_speech():
    s, name = _server(backend_options={"chunk_delay": 0.05})
    try:
        with _Collector(name) as c:
            c.send_command("speak", data=" ".join(["word"] * 40), id="long")
            c.wait_for("speech_start", utterance_id="long")
            c.send_command("cancel")
            end = c.wait_for("speech_end", utterance_id="long")
            c.wait_for("cancelled")
            assert end["interrupted"] is True
            # The cancelled utterance never completes.
            time.sleep(0.3)
            assert not any(
                e["event"] == "tts_metrics" and e.get("utterance_id") == "long"
                for e in c.events
            )
            # The server keeps working after a cancel.
            c.send_command("speak", data="after", id="next")
            c.wait_for("tts_metrics", utterance_id="next")
    finally:
        s.stop()
        s.close()


def test_idle_flush_releases_first_chunk_on_a_pause():
    s, name = _server(idle_flush_ms=100)
    try:
        with _Collector(name) as c:
            c.send_command("text", data="Thinking about")
            start = c.wait_for("speech_start", timeout=3)
            assert start["utterance_id"]
            c.send_command("text", data=" it a bit more")
            time.sleep(0.4)
            c.send_command("flush")
            # Two segments: the first chunk released on the pause, then the
            # rest at flush. The second pause did not release anything.
            assert c.wait_for("tts_metrics")["segments"] == 2
    finally:
        s.stop()
        s.close()


class _BrokenBackend(TTSBackend):
    name = "broken"

    def load(self):
        raise RuntimeError("no weights")

    def synthesize(self, request, cancel):
        yield from ()


def test_load_failure_is_reported_and_stops_the_server():
    """Nothing can reload the model, so the server ends instead of answering
    every command with the same error; `cpipe --serve tts` then exits 1."""
    name = f"tts-test{next(_names)}"
    s = TTSServer(
        TTSConfig(name=name, model="sine", play_audio=False, verbose=False),
        backend=_BrokenBackend(resolve_model("sine")),
    )
    try:
        stopped = s.listen()
        assert stopped.wait(5), "the server kept running without a model"
        assert s.wait_until_ready(5) is False
        assert "no weights" in s.load_error
        assert s._state is TTSState.ERROR
    finally:
        s.close()


def test_isolated_backend_runs_in_child_process():
    s, name = _server(isolate=True, backend_options={"chunk_delay": 0.02})
    try:
        assert "subprocess" in s._backend.name
        with _Collector(name) as c:
            c.send_command("speak", data="one two three four five six", id="iso")
            c.wait_for("speech_start", utterance_id="iso")
            c.send_command("cancel")
            c.wait_for("cancelled")
            c.send_command("speak", data="still alive", id="iso2")
            m = c.wait_for("tts_metrics", utterance_id="iso2", timeout=10)
            assert m["chunks"] == 2
            c.send_command("list_voices")
            assert c.wait_for("voices")["voices"]
    finally:
        s.stop()
        s.close()
