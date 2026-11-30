"""SpeakerPlayer callback logic, driven directly (no PortAudio needed)."""

import threading

import numpy as np

from named_pipes.tts.audio import NullPlayer, SpeakerPlayer, resample


class _Events:
    def __init__(self):
        self.items = []
        self.lock = threading.Lock()
        self.cond = threading.Condition(self.lock)

    def start(self, uid):
        with self.cond:
            self.items.append(("start", uid))
            self.cond.notify_all()

    def end(self, uid, interrupted):
        with self.cond:
            self.items.append(("end", uid, interrupted))
            self.cond.notify_all()

    def wait(self, n, timeout=2.0):
        with self.cond:
            self.cond.wait_for(lambda: len(self.items) >= n, timeout)
            return list(self.items)


def _pull(player, frames=256):
    out = np.zeros((frames, 1), dtype=np.float32)
    player._callback(out, frames, None, None)
    return out[:, 0]


def test_speaker_player_plays_then_reports_end():
    ev = _Events()
    p = SpeakerPlayer(ev.start, ev.end)
    p.sample_rate = 24_000
    p.enqueue("u1", np.full(300, 0.5, dtype=np.float32), 24_000)
    first = _pull(p)
    assert np.allclose(first, 0.5)
    second = _pull(p)  # 44 samples of audio, then silence
    assert np.allclose(second[:44], 0.5) and np.allclose(second[44:], 0.0)
    assert ev.wait(2) == [("start", "u1"), ("end", "u1", False)]
    assert not p.is_speaking


def test_speaker_player_clear_drops_queued_audio():
    ev = _Events()
    p = SpeakerPlayer(ev.start, ev.end)
    p.sample_rate = 24_000
    for _ in range(5):
        p.enqueue("u2", np.ones(1000, dtype=np.float32), 24_000)
    _pull(p)
    assert p.clear() == "u2"
    assert np.allclose(_pull(p), 0.0)
    assert p.clear() is None


def test_speaker_player_resamples_to_device_rate():
    p = SpeakerPlayer(lambda u: None, lambda u, i: None)
    p.sample_rate = 24_000
    p.enqueue("u", np.ones(441, dtype=np.float32), 44_100)
    _, chunk = p._queue.get_nowait()
    assert len(chunk) == 240


def test_resample_identity_and_length():
    x = np.arange(100, dtype=np.float32)
    assert resample(x, 24_000, 24_000) is x
    assert len(resample(x, 48_000, 24_000)) == 50


def test_null_player_tracks_utterances():
    ev = _Events()
    p = NullPlayer(ev.start, ev.end)
    p.enqueue("a", np.ones(10, np.float32), 24_000)
    p.enqueue("a", np.ones(10, np.float32), 24_000)
    assert p.is_speaking
    p.end_utterance("a")
    assert ev.items == [("start", "a"), ("end", "a", False)]
    p.enqueue("b", np.ones(10, np.float32), 24_000)
    assert p.clear() == "b" and not p.is_speaking
