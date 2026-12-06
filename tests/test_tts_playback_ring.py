"""The TTS server publishes what the speakers play to a shared-memory ring.

No PortAudio: ``SpeakerPlayer.start`` is replaced by a thread that calls the
real audio callback the way a sound card would.
"""

import itertools
import os
import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest

from named_pipes.pipes.ring import SharedAudioRing, ring_path
from named_pipes.tools.client import ToolClient
from named_pipes.tts.audio import SpeakerPlayer
from named_pipes.tts.server import TTSConfig, TTSServer

_names = itertools.count()


@pytest.fixture(autouse=True)
def _tmp_voice_cache(tmp_path, monkeypatch):
    monkeypatch.setattr("named_pipes.tts.backends.base.VOICE_CACHE_DIR", tmp_path)


def _pull(player, frames=256, time_info=None):
    out = np.zeros((frames, 1), dtype=np.float32)
    player._callback(out, frames, time_info, None)
    return out[:, 0]


# ---------------------------------------------------------------------------
# SpeakerPlayer.tap
# ---------------------------------------------------------------------------


def test_tap_receives_every_block_as_played_including_silence():
    seen = []
    p = SpeakerPlayer(lambda u: None, lambda u, i: None)
    p.sample_rate = 24_000
    p.tap = lambda block, when: seen.append((block.copy(), when))
    p.enqueue("u", np.full(300, 0.5, dtype=np.float32), 24_000)
    played = [_pull(p), _pull(p), _pull(p)]  # audio, audio then silence, silence
    assert len(seen) == 3
    for (block, when), out in zip(seen, played):
        np.testing.assert_array_equal(block, out)
        assert abs(when - time.time()) < 5.0
    assert not seen[2][0].any()  # the timeline has no gaps: silence is written too


def test_tap_timestamp_is_when_the_block_reaches_the_loudspeaker():
    stamps = []
    p = SpeakerPlayer(lambda u: None, lambda u, i: None)
    p.sample_rate = 24_000
    p.tap = lambda block, when: stamps.append(when)
    # The stream clock reads 10.0 now; this buffer hits the DAC at 10.05.
    info = SimpleNamespace(currentTime=10.0, outputBufferDacTime=10.05)
    before = time.time()
    _pull(p, time_info=info)
    assert stamps[0] == pytest.approx(before + 0.05, abs=0.02)


def test_a_failing_tap_never_breaks_playback():
    def boom(block, when):
        raise RuntimeError("ring gone")

    p = SpeakerPlayer(lambda u: None, lambda u, i: None)
    p.sample_rate = 24_000
    p.tap = boom
    p.enqueue("u", np.full(600, 0.25, dtype=np.float32), 24_000)
    assert np.allclose(_pull(p), 0.25)
    assert p.tap is None  # dropped after the first failure
    assert np.allclose(_pull(p), 0.25)


# ---------------------------------------------------------------------------
# TTSServer
# ---------------------------------------------------------------------------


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

    def wait_for(self, event, timeout=5.0):
        deadline = time.monotonic() + timeout
        with self._cond:
            while True:
                for m in self.events:
                    if m.get("event") == event:
                        return m
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise AssertionError(f"no {event} event")
                self._cond.wait(remaining)


@pytest.fixture
def sound_card(monkeypatch):
    """Stand-in for PortAudio: pumps the player's real callback in a thread."""
    pumps = []

    def start(self, sample_rate):
        self.sample_rate = sample_rate
        stop = threading.Event()

        def pump():
            t = 100.0  # stream clock
            while not stop.is_set():
                out = np.zeros((480, 1), dtype=np.float32)
                info = SimpleNamespace(currentTime=t, outputBufferDacTime=t + 0.02)
                self._callback(out, 480, info, None)
                t += 480 / sample_rate
                time.sleep(0.002)

        thread = threading.Thread(target=pump, daemon=True)
        thread.start()
        self._stream = SimpleNamespace(
            stop=lambda: (stop.set(), thread.join()), close=lambda: None
        )
        pumps.append(stop)

    monkeypatch.setattr(SpeakerPlayer, "start", start)
    yield
    for stop in pumps:
        stop.set()


def _server(**overrides):
    name = f"tts-ring-test-{os.getpid()}-{next(_names)}"
    cfg = {"name": name, "model": "sine", "verbose": False}
    cfg.update(overrides)
    server = TTSServer(TTSConfig(**cfg))
    server.listen()
    assert server.wait_until_ready(10)
    return server, name


def test_ready_means_the_ring_is_already_published(sound_card, monkeypatch):
    """`wait_until_ready` must not return while the server is still setting up."""
    open_ring = TTSServer._open_playback_ring

    def slow_open(self, rate):
        time.sleep(0.3)
        open_ring(self, rate)

    monkeypatch.setattr(TTSServer, "_open_playback_ring", slow_open)
    server, name = _server()
    try:
        assert server._ring is not None
        assert server._ring.path == ring_path(name)
    finally:
        server.stop()
        server._close()


def test_server_publishes_playback_and_says_where(sound_card):
    server, name = _server()
    try:
        with _Collector(name) as c:
            c.send_command("list_interfaces")
            assert "playback" in c.wait_for("interfaces")["interfaces"]
            c.send_command("get_playback_ring")
            info = c.wait_for("playback_ring")
            assert info["path"] == ring_path(name)
            assert info["format"] == "f32le" and info["channels"] == 1
            assert info["capacity"] == info["sample_rate"] * 10
            c.send_command("get_config")
            assert c.wait_for("config")["playback_ring"] == info["path"]

            ring = SharedAudioRing.open(info["path"])
            assert ring.sample_rate == info["sample_rate"]
            assert ring.writer_pid == os.getpid()
            c.send_command("speak", data="hello there world")
            c.wait_for("speech_end", timeout=20)
            snap = ring.snapshot()
            assert snap.anchor_time_ns > 0  # frames are time-stamped
            audio = ring.read_latest(min(snap.write_pos, ring.capacity))[:, 0]
            assert np.max(np.abs(audio)) > 0.01  # the test tone is in the ring
            # The timeline keeps running: the silence after the tone arrives too.
            deadline = time.monotonic() + 5.0
            while ring.read_latest(240).any() and time.monotonic() < deadline:
                time.sleep(0.01)
            assert not ring.read_latest(240).any()
            assert ring.write_pos > snap.write_pos
            ring.close()
        path = info["path"]
    finally:
        server.stop()
        server._close()
    assert not os.path.exists(path)  # removed on shutdown


def test_no_ring_without_speakers():
    server, name = _server(play_audio=False)
    try:
        with _Collector(name) as c:
            c.send_command("get_playback_ring")
            assert c.wait_for("playback_ring")["path"] is None
        assert not os.path.exists(ring_path(name))
    finally:
        server.stop()
        server._close()


def test_ring_can_be_turned_off(sound_card):
    server, name = _server(playback_ring=False)
    try:
        with _Collector(name) as c:
            c.send_command("get_playback_ring")
            assert c.wait_for("playback_ring")["path"] is None
            c.send_command("get_config")
            assert c.wait_for("config")["playback_ring"] is None
        assert not os.path.exists(ring_path(name))
    finally:
        server.stop()
        server._close()
