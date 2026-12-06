"""
© 2025–2026, Stefan Webb. Some Rights Reserved.

Except where otherwise noted, this work is licensed under a
Creative Commons Attribution-ShareAlike 4.0 International License
https://creativecommons.org/licenses/by-sa/4.0/deed.en

When speech is cancelled, the TTS server reports how much of it was heard:
`played_s` and `spoken_text` on `cancelled` and on the interrupted
`speech_end`. A voice agent stores that, not the whole reply it generated.

The server tests use the `sine` backend (0.2 s of tone per word) and drive the
real audio callback by hand, so exactly the intended amount is "played".
"""

import os
import queue
import time
from types import SimpleNamespace

import numpy as np
import pytest

from named_pipes.tools.client import ToolClient
from named_pipes.tts import TTSConfig, TTSServer
from named_pipes.tts.audio import SpeakerPlayer
from named_pipes.tts.server import SpokenPart, spoken_text

RATE = 24_000
WORD_S = 0.2
TEXT = "One two three four. Five six seven eight."


# ---------------------------------------------------------------------------
# spoken_text()
# ---------------------------------------------------------------------------


def _parts(*chunks: tuple[str, float]) -> list[SpokenPart]:
    return [SpokenPart(text, audio_s, done=True) for text, audio_s in chunks]


class TestSpokenText:
    PARTS: tuple = (("One two three four.", 0.8), ("Five six seven eight.", 0.8))

    def test_nothing_played(self):
        assert spoken_text(_parts(*self.PARTS), 0.0) == ""
        assert spoken_text([], 1.0) == ""

    def test_everything_played(self):
        assert spoken_text(_parts(*self.PARTS), 1.6) == " ".join(
            text for text, _ in self.PARTS
        )
        assert spoken_text(_parts(*self.PARTS), 60.0).endswith("eight.")

    def test_a_chunk_played_to_the_end_counts_whole(self):
        assert spoken_text(_parts(*self.PARTS), 0.8) == "One two three four."

    def test_cut_inside_a_chunk_keeps_whole_words(self):
        # 0.5 s into the second chunk is 13 of its 21 characters: "Five six seve".
        assert spoken_text(_parts(*self.PARTS), 1.3) == "One two three four. Five six"

    def test_cut_between_words_keeps_the_word_before(self):
        parts = _parts(("ab cd", 1.0))
        assert spoken_text(parts, 0.4) == "ab"  # 2 of 5 characters: "ab"
        assert spoken_text(parts, 0.6) == "ab"  # 3 of 5 characters: "ab "
        assert spoken_text(parts, 0.2) == ""  # 1 character: half of "ab"

    def test_a_chunk_still_being_synthesised_is_longer_than_its_audio(self):
        # 20 characters at the first chunk's measured 10 characters a second
        # will be 2 s long, though only 0.5 s of it exists yet.
        parts = [
            SpokenPart("abcdefghi.", 1.0, done=True),
            SpokenPart("one two three four..", 0.5, done=False),
        ]
        assert spoken_text(parts, 1.5) == "abcdefghi. one"

    def test_chunks_without_audio_are_skipped(self):
        parts = [SpokenPart("...", 0.0, done=True), *_parts(("Hello there.", 1.0))]
        assert spoken_text(parts, 1.0) == "Hello there."


# ---------------------------------------------------------------------------
# The server, with the audio callback driven by hand
# ---------------------------------------------------------------------------


@pytest.fixture
def manual_card(monkeypatch):
    """A sound card that plays only when the test says so."""

    def start(self, sample_rate):
        self.sample_rate = sample_rate
        self._stream = SimpleNamespace(stop=lambda: None, close=lambda: None)

    monkeypatch.setattr(SpeakerPlayer, "start", start)


def play(server, seconds: float) -> None:
    frames = round(seconds * RATE)
    info = SimpleNamespace(currentTime=100.0, outputBufferDacTime=100.02)
    server._player._callback(np.zeros((frames, 1), np.float32), frames, info, None)


class Events:
    """The events one client receives, by name."""

    NAMES = ("speaking", "speech_start", "speech_end", "cancelled", "tts_metrics")

    def __init__(self, client: ToolClient):
        self._queues = {name: queue.Queue() for name in self.NAMES}
        for name in self.NAMES:
            client.on(name)(self._queues[name].put)

    def next(self, name: str, timeout: float = 5.0) -> dict:
        try:
            return self._queues[name].get(timeout=timeout)
        except queue.Empty:
            raise AssertionError(f"no {name} event") from None


@pytest.fixture
def tts(request):
    name = f"t{os.getpid()}spoken{time.monotonic_ns() % 100_000}"
    overrides = getattr(request, "param", {})
    config = TTSConfig(
        name=name,
        model="sine",
        verbose=False,
        playback_ring=False,
        backend_options={"word_seconds": WORD_S, "sample_rate": RATE},
        **overrides,
    )
    server = TTSServer(config)
    server.listen()
    assert server.wait_until_ready(10)
    try:
        with ToolClient(name) as client:
            yield server, client, Events(client)
    finally:
        server.stop()
        server._close()


def test_cancel_reports_the_text_that_was_heard(manual_card, tts):
    server, client, events = tts
    client.send_command("speak", data=TEXT)
    events.next("tts_metrics")  # all 1.6 s are synthesised and queued
    play(server, 1.3)
    events.next("speech_start")

    client.send_command("cancel")
    cancelled = events.next("cancelled")
    assert cancelled["played_s"] == pytest.approx(1.3)
    assert cancelled["spoken_text"] == "One two three four. Five six"
    ended = events.next("speech_end")
    assert ended["interrupted"] is True
    assert ended["spoken_text"] == cancelled["spoken_text"]
    assert ended["played_s"] == cancelled["played_s"]


def test_text_is_reported_as_the_client_wrote_it(manual_card, tts):
    """Not as it was normalised for the voice model ("3" is read as "three")."""
    server, client, events = tts
    client.send_command("speak", data="Buy 3 apples today. Then come home.")
    events.next("tts_metrics")
    play(server, 4 * WORD_S)
    client.send_command("cancel")
    assert events.next("cancelled")["spoken_text"] == "Buy 3 apples today."


def test_streamed_text_cancelled_while_it_is_still_arriving(manual_card, tts):
    server, client, events = tts
    for token in ("One two ", "three four. ", "Five six ", "seven"):
        client.send_command("text", data=token)
    deadline = time.monotonic() + 5
    while not server._parts or not any(
        p.done for p in next(iter(server._parts.values()))
    ):
        assert time.monotonic() < deadline, "the first sentence was not synthesised"
        time.sleep(0.01)
    play(server, 0.6)
    client.send_command("cancel")
    assert events.next("cancelled")["spoken_text"] == "One two three"


def test_cancel_before_anything_was_played(manual_card, tts):
    _, client, events = tts
    client.send_command("speak", data=TEXT)
    events.next("tts_metrics")
    client.send_command("cancel")
    cancelled = events.next("cancelled")
    assert cancelled["played_s"] == 0.0
    assert cancelled["spoken_text"] == ""


def test_output_latency_is_not_counted_as_heard(manual_card, tts):
    server, client, events = tts
    server._player._latency = 0.25  # the last 250 ms are still in the device
    client.send_command("speak", data=TEXT)
    events.next("tts_metrics")
    play(server, 1.3)
    client.send_command("cancel")
    cancelled = events.next("cancelled")
    assert cancelled["played_s"] == pytest.approx(1.05)
    assert cancelled["spoken_text"] == "One two three four. Five"


def test_a_finished_utterance_is_forgotten(manual_card, tts):
    server, client, events = tts
    client.send_command("speak", data="One two.")
    events.next("tts_metrics")
    play(server, 1.0)  # all of it, and the silence after
    assert events.next("speech_end")["interrupted"] is False
    assert server._parts == {}


@pytest.mark.parametrize("tts", [{"play_audio": False}], indirect=True)
def test_without_speakers_what_was_heard_is_unknown(tts):
    _, client, events = tts
    client.send_command("text", data="One two three four. Five")
    events.next("speech_start")
    client.send_command("cancel")
    cancelled = events.next("cancelled")
    assert cancelled["played_s"] is None
    assert cancelled["spoken_text"] is None
