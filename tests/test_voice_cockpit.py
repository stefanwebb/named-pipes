"""
© 2025–2026, Stefan Webb. Some Rights Reserved.

Except where otherwise noted, this work is licensed under a
Creative Commons Attribution-ShareAlike 4.0 International License
https://creativecommons.org/licenses/by-sa/4.0/deed.en

Tests for the voice cockpit example (src/examples/voice_cockpit.py) and its
scripted servers (src/examples/voice_sim.py).

The end-to-end tests run the real app headlessly against the scripted servers
over real FIFOs, so they cover the whole loop: captions and word timings, a
pause held open by the turn model, barge-in, and the latency bookkeeping.
"""

import asyncio
import importlib.util
import os
import sys
import threading
import time
from pathlib import Path

import pytest

from named_pipes.tools.client import ToolClient

EXAMPLES = Path(__file__).resolve().parents[1] / "src" / "examples"


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, EXAMPLES / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


cockpit = _load("voice_cockpit")
sim = _load("voice_sim")

#: Simulation speed for the tests: fast, but slow enough to keep event order.
SPEED = 6.0


def _prefix(tag: str) -> str:
    return f"t{os.getpid()}{tag}-"


# ---------------------------------------------------------------------------
# Pure helpers
# ---------------------------------------------------------------------------


class TestThinkFilter:
    def test_plain_text_passes_through(self):
        f = cockpit.ThinkFilter()
        assert f.feed("Hello ") + f.feed("there.") + f.flush() == "Hello there."

    def test_think_block_is_dropped(self):
        f = cockpit.ThinkFilter()
        out = f.feed("<think>plan the answer</think>Sure.") + f.flush()
        assert out == "Sure."

    def test_tags_split_across_tokens(self):
        f = cockpit.ThinkFilter()
        tokens = ["<th", "ink>", "hmm", "</thi", "nk>", "Yes", "."]
        assert "".join(f.feed(t) for t in tokens) + f.flush() == "Yes."

    def test_unterminated_think_block_is_never_spoken(self):
        f = cockpit.ThinkFilter()
        assert f.feed("Okay. <think>still reasoning") + f.flush() == "Okay. "

    def test_a_lone_angle_bracket_is_not_swallowed(self):
        f = cockpit.ThinkFilter()
        assert f.feed("a <") + f.feed(" b") + f.flush() == "a < b"
        assert f.feed("ends with <") + f.flush() == "ends with <"


class TestExchange:
    def _exchange(self, **kwargs):
        return cockpit.Exchange(endpoint_ms=260, flush_ms=40, t_end=100.0, **kwargs)

    def test_total_is_the_sum_of_the_stages(self):
        ex = self._exchange(t_first_token=100.25, t_audio=100.45)
        stages = dict(ex.stages())
        assert stages["llm first token"] == pytest.approx(250)
        assert stages["tts first audio"] == pytest.approx(200)
        assert ex.total_ms == pytest.approx(260 + 40 + 250 + 200)

    def test_unfinished_exchange_has_no_total(self):
        ex = self._exchange(t_first_token=100.25)
        assert ex.total_ms is None
        assert dict(ex.stages())["tts first audio"] is None

    def test_waterfall_draws_each_stage(self):
        done = cockpit.waterfall(self._exchange(t_first_token=100.25, t_audio=100.45))
        assert "750 ms" in done.plain
        for label in ("endpoint", "asr flush", "llm first token", "tts first audio"):
            assert label in done.plain
        pending = cockpit.waterfall(self._exchange()).plain
        assert "…" in pending
        assert "voice-to-voice" in pending


class TestWordHelpers:
    WORDS: tuple = (
        {"word": "hello", "start": 10.0, "end": 10.4},
        {"word": "there", "start": 10.6, "end": 11.0},
    )

    def test_strip_is_proportional_to_time(self):
        strip = cockpit.word_strip(list(self.WORDS), width=10).plain
        assert strip == "████··████"

    def test_replay_dims_words_not_yet_reached(self):
        strip = cockpit.word_strip(list(self.WORDS), width=10, upto=0.2)
        styles = {str(span.style) for span in strip.spans}
        assert "grey37" in styles

    def test_mean_shift(self):
        after = [dict(w, start=w["start"] + 0.02) for w in self.WORDS]
        assert cockpit.mean_shift_ms(list(self.WORDS), after) == pytest.approx(20)
        assert cockpit.mean_shift_ms(list(self.WORDS), after[:1]) is None

    def test_sparkline_spans_the_range(self):
        assert cockpit.sparkline([1, 2, 3]) == "▁▅█"
        assert cockpit.sparkline([]) == ""


def test_chat_messages_merge_consecutive_roles():
    history = [
        {"role": "assistant", "content": "orphaned reply"},
        {"role": "user", "content": "Can you remind me to"},
        {"role": "user", "content": "call the vet?"},
        {"role": "assistant", "content": "Done."},
    ]
    messages = cockpit.chat_messages(history, "be brief")
    assert messages == [
        {"role": "system", "content": "be brief"},
        {"role": "user", "content": "Can you remind me to call the vet?"},
        {"role": "assistant", "content": "Done."},
    ]
    assert history[1]["content"] == "Can you remind me to"  # not mutated


def test_chat_messages_tell_the_model_about_an_interruption():
    history = [
        {"role": "user", "content": "How does it work?"},
        # Only what the user heard of the reply before talking over it.
        {"role": "assistant", "content": "It listens while", "interrupted": True},
        {"role": "user", "content": "Shorter, please."},
        {"role": "assistant", "content": "It listens."},
        {"role": "user", "content": "Thanks."},
    ]
    messages = cockpit.chat_messages(history, "be brief")
    assert messages == [
        {"role": "system", "content": "be brief"},
        {"role": "user", "content": "How does it work?"},
        {"role": "assistant", "content": "It listens while"},
        {"role": "user", "content": f"{cockpit.INTERRUPTION_NOTE} Shorter, please."},
        {"role": "assistant", "content": "It listens."},
        {"role": "user", "content": "Thanks."},  # only the turn after the cut
    ]
    assert history[2]["content"] == "Shorter, please."  # not mutated


# ---------------------------------------------------------------------------
# Scripted servers
# ---------------------------------------------------------------------------


def test_canned_reply_matches_the_last_user_message():
    reply = sim.canned_reply(
        [
            {"role": "user", "content": "Perfect, thanks."},
            {"role": "assistant", "content": "Any time."},
            {"role": "user", "content": "What can you do?"},
        ]
    )
    assert reply.startswith("I'm three small servers")
    assert sim.canned_reply([{"role": "user", "content": "xyzzy"}]) == sim.FALLBACK


def _stt_events(turn: str) -> list[dict]:
    """Say one sentence with a mid-turn pause and return the turn events."""
    server = sim.SimSTT(f"{_prefix('s')}stt", speed=20.0)
    server.turn = turn
    server.listen()
    events: list[dict] = []
    try:
        with ToolClient(server._tool_name) as client:
            for name in ("speech_start", "speech_pause", "speech_resume", "speech_end"):
                client.on(name)(events.append)
            aligned = threading.Event()

            @client.on("speech")
            def _(msg):
                if msg.get("words_source") == "aligner":
                    events.append(msg)
                    aligned.set()

            client.send_command("start")
            assert server.listening.wait(2)
            server.say("Can you remind me to", "call the vet at four?")
            assert aligned.wait(2)
            time.sleep(0.1)
    finally:
        server.close()
    return events


def test_turn_model_holds_a_pause_open():
    events = _stt_events("smart-turn")
    names = [e["event"] for e in events]
    assert names == [
        "speech_start",
        "speech_pause",
        "speech_resume",
        "speech_end",
        "speech",
    ]
    end = events[3]
    assert end["text"] == "Can you remind me to call the vet at four?"
    assert end["reason"] == "turn_model"
    assert end["pauses"] == 1
    assert [w["word"] for w in end["asr_words"]] == end["text"].split()
    starts = [w["start"] for w in end["asr_words"]]
    assert starts == sorted(starts)


def test_silence_endpointing_splits_the_same_sentence():
    events = _stt_events("silence")
    ends = [e for e in events if e["event"] == "speech_end"]
    assert [e["text"] for e in ends] == [
        "Can you remind me to",
        "call the vet at four?",
    ]
    assert all(e["reason"] == "silence" for e in ends)
    assert "speech_pause" not in [e["event"] for e in events]
    assert ends[0]["endpoint_ms"] > 2 * sim.PAUSE_MS


def test_scripted_user_gives_a_slow_client_real_time():
    """A fast script must not give up on a client that reacts in real time."""
    world = sim.SimWorld(prefix=_prefix("w"), speed=50.0, loop=False)
    try:
        # One simulated second is 20 ms at this speed; the client takes 300 ms.
        reacted = threading.Event()
        timer = threading.Timer(0.3, reacted.set)
        timer.start()
        assert world._wait(reacted.is_set, timeout=1)
        timer.join()

        # An answer that began before the user's last turn ended, still
        # playing or just cut off by a barge-in, is not the answer to it.
        world.tts.last_start, world.stt.last_end = 10.0, 12.0
        assert not world._answer_started()
        world.tts.last_start = 12.5
        assert world._answer_started()
    finally:
        world.close()


# ---------------------------------------------------------------------------
# The app, headless, against the scripted servers
# ---------------------------------------------------------------------------


async def _until(pilot, condition, timeout: float = 30.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if condition():
            return True
        await pilot.pause(0.05)
    return False


def test_scripted_conversation_end_to_end():
    async def run():
        world = sim.SimWorld(prefix=_prefix("e"), speed=SPEED, loop=False).start()
        app = cockpit.VoiceCockpit(world.names, barge_in=True, simulated=True)
        try:
            async with app.run_test(size=(150, 46)) as pilot:
                idle = lambda: (
                    world.finished.is_set()
                    and app.assistant is None
                    and app.user is None
                )
                assert await _until(pilot, idle, timeout=90), "script did not finish"
                # The forced aligner reports a little after the last turn.
                await _until(pilot, lambda: app.last_user.words_source == "aligner", 5)
                return app
        finally:
            app.shutdown()
            world.close()

    app = asyncio.run(run())

    # Shutting down removed every FIFO the app and the servers created.
    assert not list(Path("/tmp").glob(f"tool-{_prefix('e')}*"))

    users = [t for t in app.turns if t.role == "user"]
    agents = [t for t in app.turns if t.role == "assistant"]
    assert [t.text for t in users] == [
        "Hey, what can this pipeline actually do?",
        "Can you remind me to call the vet at four?",
        "How does it know when I have finished talking?",
        "Hang on, just give me the short version.",
        "Perfect, thanks.",
    ]
    assert all(t.status == "final" for t in users)
    assert users[1].end["pauses"] == 1  # the turn model held the pause open

    # The long answer was cut off by the user; everything else was finished.
    assert [t.status for t in agents] == [
        "final",
        "final",
        "interrupted",
        "final",
        "final",
    ]
    assert app.interruptions == 1
    assert agents[2].note == "barge-in"
    assert agents[3].text.startswith("Short version")
    assert agents[4].text == "Any time."

    # The model is told what the user heard of the answer they talked over,
    # not all of what it wrote, and that it was interrupted.
    cut = agents[2]
    assert cut.heard and len(cut.heard) < len(cut.text)
    assert " ".join(cut.text.split()).startswith(cut.heard)
    assert cut.entry == {"role": "assistant", "content": cut.heard, "interrupted": True}
    assert all(t.heard is None for t in agents if t is not cut)
    sent = cockpit.chat_messages(app.history, "be brief")
    assert sent[6] == {"role": "assistant", "content": cut.heard}
    assert sent[7]["content"] == (
        f"{cockpit.INTERRUPTION_NOTE} Hang on, just give me the short version."
    )
    assert sum(cockpit.INTERRUPTION_NOTE in m["content"] for m in sent) == 1

    # Every reply that reached the speakers has a full latency breakdown.
    assert len(app.exchanges) == 5
    for ex in app.exchanges:
        assert ex.total_ms is not None
        assert ex.total_ms > ex.endpoint_ms
    assert agents[-1].exchange.ttfa_ms is not None

    # Word timings: live from the recognizer, then refined by the aligner.
    last = app.last_user
    assert last.words_source == "aligner"
    assert [w["word"] for w in last.words] == ["Perfect,", "thanks."]
    assert last.shift_ms is not None

    # History alternates, ready for the next request.
    assert [m["role"] for m in app.history] == ["user", "assistant"] * 5
    assert app.phase() == "listening"


def _interrupt_a_reply(tag: str, before, cancelled: dict | None = None):
    """Run the app, fake a reply in progress, interrupt it; return the app.

    *before* prepares the reply's turn. With *cancelled*, that event is handed
    to the app in place of the TTS server's own answer.
    """

    async def run():
        world = sim.SimWorld(prefix=_prefix(tag), speed=SPEED, loop=False)
        for server in (world.stt, world.chat, world.tts):
            server.listen()  # the servers, without the scripted user
        app = cockpit.VoiceCockpit(world.names, barge_in=True, simulated=True)
        try:
            async with app.run_test(size=(150, 46)) as pilot:
                assert await _until(pilot, lambda: "tts" in app.clients)
                app.history.append({"role": "user", "content": "Tell me a story."})
                turn = app._add_turn("assistant")
                turn.exchange = cockpit.Exchange()
                before(app, turn)
                app.assistant = turn
                if cancelled is not None:
                    tts = app.clients.pop("tts")  # nothing reaches the TTS server
                app._interrupt("barge-in")
                if cancelled is not None:
                    app._on_tts_cancelled(cancelled)
                    app.clients["tts"] = tts  # so that shutdown closes its pipe
                assert await _until(pilot, lambda: not app._cuts)
                return app
        finally:
            app.shutdown()
            world.close()

    return asyncio.run(run())


def test_a_reply_cut_off_before_any_audio_is_not_in_the_history():
    def thinking(app, turn):
        turn.text = "Once upon a"  # generated, but the TTS server has said nothing

    app = _interrupt_a_reply("n", thinking)
    assert app.history == [{"role": "user", "content": "Tell me a story."}]
    app.history.append({"role": "user", "content": "A short one."})
    assert cockpit.chat_messages(app.history, "s")[1:] == [
        {"role": "user", "content": "Tell me a story. A short one."}
    ]


def test_a_tts_server_that_cannot_say_what_was_heard():
    """No speakers on the server, or an older one: keep what was generated."""

    def spoken(app, turn):
        turn.text = "Once upon a time there was"

    unknown = {"event": "cancelled", "utterance_id": "u1", "spoken_text": None}
    app = _interrupt_a_reply("u", spoken, cancelled=unknown)
    assert app.history[1] == {
        "role": "assistant",
        "content": "Once upon a time there was",
        "interrupted": True,
    }
    assert app.turns[-1].heard is None


def test_keys_drive_the_live_servers():
    async def run():
        world = sim.SimWorld(prefix=_prefix("k"), speed=SPEED, loop=False).start()
        app = cockpit.VoiceCockpit(world.names, barge_in=False, simulated=True)
        try:
            async with app.run_test(size=(150, 46)) as pilot:
                assert await _until(
                    pilot, lambda: app.pipeline.get("turn") == "smart-turn"
                )
                assert await _until(pilot, lambda: app.states["stt"] == "listening")
                assert app.started_mic

                await pilot.press("t")  # swap the turn detector on the live server
                assert await _until(
                    pilot, lambda: app.pipeline.get("turn") == "silence"
                )
                assert world.stt.turn == "silence"
                assert await _until(pilot, lambda: app.states["stt"] == "listening")

                await pilot.press("b")
                assert app.barge_in

                await pilot.press("m")  # mute
                assert await _until(pilot, lambda: app.states["stt"] == "paused")
                # A reply already under way finishes first; then the banner
                # shows the closed microphone.
                assert await _until(pilot, lambda: app.phase() == "muted")

                # While the app closes, the redraw timer and late pipe events
                # can still arrive after the widgets are gone: both are ignored.
                await app.query("#banner").remove()
                app._tick()
                app.on_pipe_event(cockpit.PipeEvent("stt", {"event": "pong"}))
        finally:
            app.shutdown()
            world.close()

    asyncio.run(run())


# ---------------------------------------------------------------------------
# Health check: a server that goes away, and comes back
# ---------------------------------------------------------------------------


@pytest.fixture
def fast_health(monkeypatch):
    """Ping every 100 ms and give up on a server after 500 ms."""
    monkeypatch.setattr(cockpit, "HEALTH_INTERVAL_S", 0.1)
    monkeypatch.setattr(cockpit, "HEALTH_TIMEOUT_S", 0.5)
    monkeypatch.setattr(cockpit, "CONNECT_TIMEOUT_S", 0.5)


def _with_servers(tag: str, scenario):
    """Run the app against the scripted servers (no scripted user)."""

    async def run():
        world = sim.SimWorld(prefix=_prefix(tag), speed=SPEED, loop=False)
        for server in (world.stt, world.chat, world.tts):
            server.listen()
        app = cockpit.VoiceCockpit(world.names, barge_in=True, simulated=True)
        try:
            async with app.run_test(size=(150, 46)) as pilot:
                connected = lambda: all(
                    app.states[s] not in ("connecting", "down") for s in app.names
                )
                assert await _until(pilot, connected)
                await scenario(app, pilot, world)
                return app
        finally:
            app.shutdown()
            world.close()

    return asyncio.run(run())


def test_healthy_servers_are_not_reported_down(fast_health):
    async def scenario(app, pilot, world):
        await pilot.pause(1.5)  # three times the timeout, with nothing happening
        assert app.down == set(), _diagnose(app, world)
        assert app.phase() == "listening", _diagnose(app, world)

    _with_servers("h", scenario)


async def _say(world, sentence: str) -> None:
    """Have the scripted user speak, without stopping the app while they do.

    ``say`` sleeps through the sentence on the thread that calls it. Called
    straight from a scenario that is the app's own event loop, so the health
    check does not run meanwhile; on a slow machine the sentence outlasts
    ``fast_health``'s half second, and every server that was only waiting to
    be pinged is reported down.
    """
    await asyncio.to_thread(world.stt.say, sentence)


def _diagnose(app, world) -> str:
    """What the app and the servers looked like, for a failed assertion."""
    from textual.widgets import RichLog

    try:
        tape = [
            "".join(segment.text for segment in strip)
            for strip in app.query_one("#tape", RichLog).lines[-60:]
        ]
    except Exception as exc:  # the app is closing
        tape = [f"(no tape: {exc})"]
    servers = {
        source: {
            "subscribers": sorted(server._subscribers),
            "listening": server._text_listener_thread is not None
            and server._text_listener_thread.is_alive(),
            "pipe": os.path.exists(server.pipe_path),
        }
        for source, server in (
            ("stt", world.stt),
            ("chat", world.chat),
            ("tts", world.tts),
        )
    }
    return "\n".join(
        [
            f"states={app.states} down={app.down} clients={sorted(app.clients)}",
            f"turns={[(t.role, t.text) for t in app.turns]}",
            f"history={app.history}",
            f"servers={servers}",
            "tape:",
            *tape,
        ]
    )


def test_a_server_that_stops_answering_is_reported_and_reconnected(fast_health):
    async def scenario(app, pilot, world):
        # A crash: the server stops answering but its pipe stays on disk.
        world.chat.stop()
        assert await _until(pilot, lambda: "chat" in app.down, 5)
        assert app.states["chat"] == "down"
        assert app.phase() == "down"
        assert "chat" not in app.clients

        # The user speaks anyway: the turn is kept, and nothing waits on a reply.
        await _say(world, "Are you still there?")
        assert await _until(pilot, lambda: len(app.history) == 1)
        assert app.assistant is None

        # The server is started again under the same name.
        world.chat.close()
        world.chat = sim.SimChat(world.names["chat"], SPEED)
        world.chat.listen()
        assert await _until(pilot, lambda: app.states["chat"] == "idle", 10)
        assert app.down == set()
        assert app.phase() == "listening"

        # The conversation carries on, with the unanswered turn in the context.
        await _say(world, "What can you do?")
        replied = lambda: any(t.role == "assistant" and t.text for t in app.turns)
        assert await _until(pilot, replied, 10), _diagnose(app, world)
        assert [m["role"] for m in app.history[:2]] == ["user", "user"]

    _with_servers("r", scenario)


def test_a_server_that_says_it_is_stopping_is_down_at_once(fast_health):
    async def scenario(app, pilot, world):
        app._send("tts", "stop")  # as `cpipe tts stop` does from another client
        assert await _until(pilot, lambda: app.states["tts"] == "down", 2)
        assert app.phase() == "down"

    _with_servers("s", scenario)


def test_a_reply_is_released_when_its_server_goes_down(fast_health):
    async def scenario(app, pilot, world):
        # The model has answered and the reply is waiting to be spoken.
        turn = app._add_turn("assistant")
        turn.exchange = cockpit.Exchange()
        turn.text, turn.llm_done = "Here is the answer.", True
        app.assistant = turn
        assert app.phase() == "thinking"

        world.tts.stop()
        assert await _until(pilot, lambda: "tts" in app.down, 5)
        assert app.assistant is None  # not stuck on "thinking"
        assert turn.status == "final"
        assert turn.note == "tts server went down"

        # And one that the chat server was still writing.
        turn = app._add_turn("assistant")
        turn.exchange = cockpit.Exchange()
        app.assistant, app._llm_streaming = turn, True
        world.chat.stop()
        assert await _until(pilot, lambda: "chat" in app.down, 5)
        assert app.assistant is None
        assert turn.note == "chat server went down"
        assert not app._llm_streaming

    _with_servers("d", scenario)


def test_timers_after_the_widgets_are_gone():
    """The health check and the no-audio timeout can fire while the app closes."""

    async def scenario(app, pilot, world):
        # A reply waiting for audio, and one the chat server is still writing.
        turn = app._add_turn("assistant")
        turn.exchange = cockpit.Exchange()
        turn.gen, turn.llm_done = 7, True
        app.assistant = turn
        streaming = app._add_turn("assistant")
        streaming.exchange = cockpit.Exchange()
        streaming.gen = 8

        await app.query("#banner").remove()
        await app.query("#tape").remove()
        await app.query("#conversation").remove()

        # No awaits from here on, so the real timers cannot run in between.
        app._check_health()  # every server healthy: pinged

        app._give_up(7)
        assert app.assistant is None
        assert turn.status == "final"
        assert turn.note == "no audio"

        # The chat server stops answering while it writes a reply.
        app.assistant, app._llm_streaming = streaming, True
        app._last_seen["chat"] = time.monotonic() - 1000
        app._check_health()
        assert "chat" in app.down
        assert app.states["chat"] == "down"
        assert "chat" not in app.clients
        assert not app._llm_streaming
        assert app.assistant is None
        assert streaming.status == "final"
        assert streaming.note == "chat server went down"

    _with_servers("g", scenario)


def test_a_loading_server_is_given_time(fast_health, monkeypatch):
    """The STT server cannot answer a ping while it swaps pipelines."""
    monkeypatch.setattr(cockpit, "LOADING_GRACE_S", 30.0)

    async def scenario(app, pilot, world):
        world.stt.set_state(sim._State("loading"))
        assert await _until(pilot, lambda: app.states["stt"] == "loading")
        world.stt.stop()  # silent, as during a long load
        await pilot.pause(1.5)
        assert "stt" not in app.down

    _with_servers("l", scenario)


def test_subscribe_gives_up_on_a_pipe_nobody_answers(tmp_path):
    from named_pipes.tools.server import ToolServer

    name = f"{_prefix('q')}quiet"
    with ToolServer(name, description="stub", help_text="stub"):  # not listening
        client = ToolClient(name)
        client.listen()
        try:
            started = time.monotonic()
            assert client.subscribe(timeout=0.3) is False
            assert time.monotonic() - started < 2
        finally:
            client.close()
