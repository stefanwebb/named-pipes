"""
© 2025–2026, Stefan Webb. Some Rights Reserved.

Except where otherwise noted, this work is licensed under a
Creative Commons Attribution-ShareAlike 4.0 International License
https://creativecommons.org/licenses/by-sa/4.0/deed.en

Voice cockpit: a full-screen voice agent that shows what the pipeline is doing.

It wires the STT, chat and TTS servers into a spoken loop and draws, live:

* captions with per-word timings (recognizer times first, then the forced
  aligner's refinement), which ``r`` replays in time;
* the end-of-turn decision: pauses the turn model held open, the reason a
  turn ended and its probability;
* a latency waterfall from the end of your speech to the first audio;
* barge-in, and every event that crosses the three pipes.

Try it with no microphone or models (scripted servers, see voice_sim.py)::

    python src/examples/voice_cockpit.py --simulate

Or against the real servers::

    cpipe --serve stt --turn smart-turn     # Terminal 1
    cpipe --serve tts                       # Terminal 2
    # Terminal 3: the LLM, with reasoning off so it is not read aloud
    cpipe --serve chat --chat-json '{"template_kwargs": {"enable_thinking": false}, "backend_kwargs": {"max_tokens": 256}}'
    python src/examples/voice_cockpit.py    # Terminal 4

Keys: ``m`` mic, ``b`` barge-in, ``t`` swap the turn detector on the live
server, ``i`` interrupt, ``r`` replay word timings, ``c`` clear, ``q`` quit.

Barge-in needs the microphone not to hear the speakers, or the agent would
interrupt itself. Start the STT server with an echo canceller and the cockpit
turns barge-in on by itself::

    cpipe --serve stt --turn smart-turn --aec kalman

Without one it is off by default with real servers; turn it on (``--barge-in``
or ``b``) when you wear headphones.
"""

from __future__ import annotations

import argparse
import functools
import os
import sys
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime
from typing import ClassVar

from rich.table import Table
from rich.text import Text
from textual.app import App, ComposeResult
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.css.query import NoMatches
from textual.message import Message
from textual.widgets import Footer, RichLog, Static

from named_pipes.paths import tool_pipe_path
from named_pipes.tools.client import ToolClient
from named_pipes.utils import _is_fifo_connected

SYSTEM_PROMPT = (
    "You are a friendly voice assistant. Your replies are spoken aloud, so "
    "answer in one or two short sentences of plain speech, with no Markdown, "
    "lists or emoji."
)
HISTORY_MESSAGES = 12
#: Put before the user's next message after they talked over a reply. It is
#: in the user's words, not the assistant's: a model copies the style of its
#: own earlier turns, and a note there would end up being spoken aloud.
INTERRUPTION_NOTE = "(I interrupted you there and did not hear the rest.)"
#: Seconds to wait for audio after the LLM finishes before giving up on a turn.
NO_AUDIO_TIMEOUT_S = 8.0
#: Health check: every server is pinged this often, and is taken to be down
#: when nothing at all has come from it for HEALTH_TIMEOUT_S.
HEALTH_INTERVAL_S = 2.0
HEALTH_TIMEOUT_S = 6.0
#: A server that said it is loading may not answer for a while: the STT server
#: swaps pipelines on the thread that would answer the ping.
LOADING_GRACE_S = 120.0
#: How long a (re)connection waits for the server to confirm the subscription.
CONNECT_TIMEOUT_S = 3.0
MIC_OPEN_STATES = {"listening", "transcribing"}
BARS = "▁▂▃▄▅▆▇█"

STAGE_STYLES = {
    "endpoint": "yellow",
    "asr flush": "cyan",
    "llm first token": "magenta",
    "tts first audio": "green",
}
SOURCE_STYLES = {"stt": "cyan", "chat": "magenta", "tts": "green", "app": "white"}


# ---------------------------------------------------------------------------
# Pure helpers (unit-tested without a terminal)
# ---------------------------------------------------------------------------


class ThinkFilter:
    """Drops ``<think>…</think>`` blocks from a token stream.

    Reasoning models emit their scratchpad inline; it must not be spoken.
    Text is held back only while it could be the start of a tag.
    """

    OPEN, CLOSE = "<think>", "</think>"

    def __init__(self) -> None:
        self._buf = ""
        self._thinking = False

    def feed(self, text: str) -> str:
        self._buf += text
        out = []
        while self._buf:
            tag = self.CLOSE if self._thinking else self.OPEN
            pos = self._buf.find(tag)
            if pos >= 0:
                if not self._thinking:
                    out.append(self._buf[:pos])
                self._buf = self._buf[pos + len(tag) :]
                self._thinking = not self._thinking
                continue
            # Keep a tail that might be the first characters of the tag.
            keep = next(
                (n for n in range(len(tag) - 1, 0, -1) if self._buf.endswith(tag[:n])),
                0,
            )
            if not self._thinking:
                out.append(self._buf[: len(self._buf) - keep])
            self._buf = self._buf[len(self._buf) - keep :]
            break
        return "".join(out)

    def flush(self) -> str:
        """End of stream: release held text that turned out not to be a tag."""
        out = "" if self._thinking else self._buf
        self._buf = ""
        self._thinking = False
        return out


@dataclass
class Exchange:
    """Timing of one user turn → first assistant audio (monotonic seconds)."""

    endpoint_ms: float = 0.0  # silence the endpointer waited through
    flush_ms: float = 0.0  # recognizer flush after the decision
    reason: str | None = None
    turn_prob: float | None = None
    t_end: float = 0.0  # speech_end received
    t_first_token: float | None = None
    t_audio: float | None = None
    ttfa_ms: float | None = None  # the TTS server's own measurement
    rtfx: float | None = None

    def stages(self) -> list[tuple[str, float | None]]:
        """(label, milliseconds) in order; None while a stage is unfinished."""
        llm = tts = None
        if self.t_first_token is not None:
            llm = 1000 * (self.t_first_token - self.t_end)
            if self.t_audio is not None:
                tts = 1000 * (self.t_audio - self.t_first_token)
        return [
            ("endpoint", float(self.endpoint_ms or 0)),
            ("asr flush", float(self.flush_ms or 0)),
            ("llm first token", llm),
            ("tts first audio", tts),
        ]

    @property
    def total_ms(self) -> float | None:
        """End of the user's speech to the first audio, or None if unfinished."""
        values = [ms for _, ms in self.stages()]
        return None if None in values else sum(values)


def waterfall(ex: Exchange, width: int = 28) -> Text:
    """Draw *ex* as offset bars: each stage starts where the last one ended."""
    stages = ex.stages()
    known = sum(ms for _, ms in stages if ms is not None)
    scale = width / max(known, 1.0)
    out = Text()
    offset = 0.0
    for label, ms in stages:
        out.append(f"{label:<16}", style="dim")
        if ms is None:
            out.append(" " * round(offset * scale) + "…\n", style="dim")
            continue
        cells = max(1, round(ms * scale))
        out.append(" " * min(round(offset * scale), width - 1))
        out.append("█" * cells, style=STAGE_STYLES[label])
        out.append(f" {ms:.0f} ms\n")
        offset += ms
    total = ex.total_ms
    out.append(f"{'voice-to-voice':<16}", style="bold")
    if total is None:
        out.append("…", style="dim")
    else:
        out.append("━" * width, style="bold white")
        out.append(f" {total:.0f} ms", style="bold")
    return out


def sparkline(values: list[float]) -> str:
    if not values:
        return ""
    lo, hi = min(values), max(values)
    span = (hi - lo) or 1.0
    return "".join(BARS[round((v - lo) / span * (len(BARS) - 1))] for v in values)


def word_strip(words: list[dict], width: int = 40, upto: float | None = None) -> Text:
    """One row where each word's block is as wide as the word is long in time.

    Gaps between words are dots. With *upto* (seconds from the first word),
    only the part already "spoken" is lit, for the replay.
    """
    if not words:
        return Text("")
    t0, t1 = words[0]["start"], words[-1]["end"]
    span = max(t1 - t0, 1e-3)
    cells = [("·", "dim")] * width
    for i, w in enumerate(words):
        a = round((w["start"] - t0) / span * width)
        b = max(a + 1, round((w["end"] - t0) / span * width))
        lit = upto is None or (w["start"] - t0) <= upto
        style = ("dodger_blue2" if i % 2 else "bright_cyan") if lit else "grey37"
        for c in range(a, min(b, width)):
            cells[c] = ("█", style)
    out = Text()
    for char, style in cells:
        out.append(char, style=style)
    return out


def mean_shift_ms(before: list[dict], after: list[dict]) -> float | None:
    """Average absolute change in word start times, or None if they differ."""
    if not before or len(before) != len(after):
        return None
    return (
        1000
        * sum(abs(a["start"] - b["start"]) for a, b in zip(before, after))
        / len(before)
    )


def chat_messages(history: list[dict], system: str) -> list[dict]:
    """The request body: system prompt plus recent history.

    Consecutive messages from one role are merged, because an interrupted
    reply can leave two user turns in a row and some chat templates reject that.

    An assistant message marked ``interrupted`` holds only what the user heard
    of it, and the user's next message starts with :data:`INTERRUPTION_NOTE`.
    """
    merged: list[dict] = []
    cut = False  # the assistant's last message was interrupted
    for m in history[-HISTORY_MESSAGES:]:
        content = m["content"]
        if m["role"] == "user":
            if cut:
                content = f"{INTERRUPTION_NOTE} {content}"
            cut = False
        else:
            cut = bool(m.get("interrupted"))
        if merged and merged[-1]["role"] == m["role"]:
            merged[-1]["content"] = f"{merged[-1]['content']} {content}"
        else:
            merged.append({"role": m["role"], "content": content})
    while merged and merged[0]["role"] != "user":
        merged.pop(0)
    return [{"role": "system", "content": system}, *merged]


# ---------------------------------------------------------------------------
# Pipe plumbing
# ---------------------------------------------------------------------------


class PipeEvent(Message):
    """An event from one of the servers, delivered on the UI thread."""

    def __init__(self, source: str, msg: dict) -> None:
        super().__init__()
        self.source = source
        self.msg = msg


class _Tap(ToolClient):
    """ToolClient that forwards every event to one callback."""

    def __init__(self, name: str, source: str, sink) -> None:
        super().__init__(name)
        self._source = source
        self._sink = sink

    def msg_handler_fn(self, msg: dict, _pid: int | None):
        if msg.get("event") == "subscribed":
            self._subscribed.set()
            return
        self._sink(self._source, msg)


@dataclass
class Turn:
    role: str  # "user" | "assistant"
    widget: Static
    text: str = ""
    status: str = "live"  # live | final | interrupted
    note: str = ""
    # user turns
    words: list[dict] = field(default_factory=list)
    words_source: str | None = None
    asr_words: list[dict] = field(default_factory=list)
    shift_ms: float | None = None
    end: dict = field(default_factory=dict)
    # assistant turns
    gen: int = 0
    exchange: Exchange | None = None
    llm_done: bool = False
    synth_done: bool = False
    tokens: int = 0
    #: This reply's message in the chat history, once it has one.
    entry: dict | None = None
    #: What the user heard of an interrupted reply; None when not known.
    heard: str | None = None


# ---------------------------------------------------------------------------
# The app
# ---------------------------------------------------------------------------


def _skip_if_closed(draw):
    """A drawing step that does nothing once the app's widgets are gone.

    Timers and late pipe events can still fire while the app closes: what they
    change still happens, only the drawing is skipped.
    """

    @functools.wraps(draw)
    def wrapper(self, *args, **kwargs):
        try:
            return draw(self, *args, **kwargs)
        except NoMatches:
            return None

    return wrapper


class VoiceCockpit(App):
    CSS = """
    #banner { height: 3; padding: 1 2 0 2; }
    #status { height: 2; padding: 0 2; color: $text-muted; }
    #body { height: 1fr; }
    #conversation { width: 3fr; border: round $primary; padding: 0 1; }
    #side { width: 2fr; min-width: 50; }
    #side Static { border: round $secondary; padding: 0 1; height: auto; }
    #tape { height: 9; border: round $surface-lighten-2; padding: 0 1; overflow-x: hidden; scrollbar-size-vertical: 1; }
    .turn { margin-bottom: 1; }
    """
    BINDINGS: ClassVar = [
        ("m", "toggle_mic", "Mic"),
        ("b", "toggle_barge_in", "Barge-in"),
        ("t", "swap_turn", "Swap turn detector"),
        ("i", "interrupt", "Interrupt"),
        ("r", "replay", "Replay words"),
        ("c", "clear", "Clear"),
        ("q", "quit", "Quit"),
    ]

    def __init__(
        self,
        names: dict[str, str] | None = None,
        *,
        barge_in: bool = False,
        turn_model: str = "smart-turn",
        system_prompt: str = SYSTEM_PROMPT,
        simulated: bool = False,
    ) -> None:
        super().__init__()
        self.names = names or {"stt": "stt", "chat": "chat", "tts": "tts"}
        self.barge_in = barge_in
        self._barge_in_chosen = barge_in  # set by the user, not inferred
        self.turn_model = turn_model
        self.system_prompt = system_prompt
        self.simulated = simulated

        self.clients: dict[str, _Tap] = {}
        self.states = {"stt": "connecting", "chat": "connecting", "tts": "connecting"}
        self.pipeline: dict = {}
        self.tts_config: dict = {}
        self.started_mic = False
        self._asked_start = False

        self.history: list[dict] = []
        self.turns: list[Turn] = []
        self.exchanges: list[Exchange] = []
        self.user: Turn | None = None  # the turn being spoken now
        self.last_user: Turn | None = None
        self.assistant: Turn | None = None  # the reply in flight
        self.pause: dict | None = None  # the mid-turn pause in effect
        self.interruptions = 0

        self._gen = 0
        self._ignoring_turn = False  # half-duplex: a turn that is our own voice
        self._llm_streaming = False
        self._stale_streams = 0  # interrupted generations still streaming
        # Interrupted replies whose `cancelled` (how much was heard) is awaited.
        self._cuts: deque[Turn] = deque()
        # Health: servers that stopped answering, the ones being reconnected,
        # and when each was last heard from (time.monotonic()).
        self.down: set[str] = set()
        self._reconnecting: set[str] = set()
        self._connectors: list[threading.Thread] = []
        self._last_seen: dict[str, float] = {}
        self._request_pending = False
        self._think = ThinkFilter()
        self._tts_speaking = False
        self._replay_t0: float | None = None
        self._frame = 0
        self._pipes_closed = False

    # --- layout ---

    def compose(self) -> ComposeResult:
        yield Static(id="banner")
        yield Static(id="status")
        with Horizontal(id="body"):
            yield VerticalScroll(id="conversation")
            with Vertical(id="side"):
                yield Static(id="turn-panel")
                yield Static(id="latency-panel")
                yield Static(id="words-panel")
        yield RichLog(id="tape", max_lines=300, wrap=False)
        yield Footer()

    def on_mount(self) -> None:
        self.title = "named-pipes voice cockpit"
        self.query_one("#conversation").border_title = "Conversation"
        self.query_one("#turn-panel").border_title = "End of turn"
        self.query_one(
            "#latency-panel"
        ).border_title = "Latency: your last word → first audio"
        self.query_one("#words-panel").border_title = "Word timings"
        self.query_one("#tape").border_title = "Pipe traffic"
        self._render_all()
        self.set_interval(0.1, self._tick)
        self.set_interval(HEALTH_INTERVAL_S, self._check_health)
        threading.Thread(
            target=self._connect, daemon=True, name="cockpit-connect"
        ).start()

    # --- connection (worker thread) ---

    def _sink(self, source: str, msg: dict) -> None:
        if not self._pipes_closed:
            try:
                self.post_message(PipeEvent(source, msg))
            except Exception:
                pass  # the app is shutting down

    def _connect(self) -> None:
        for source in self.names:
            self._connect_source(source)

    def _connect_source(self, source: str) -> None:
        """Connect (or reconnect) to one server and report how it went."""
        name = self.names[source]
        client = None
        try:
            if not os.path.exists(tool_pipe_path(name)):
                raise FileNotFoundError("its pipe is not there")
            if self._pipes_closed:
                return
            client = _Tap(name, source, self._sink)
            client.listen()
            client.send_command("subscribe")
            deadline = time.monotonic() + CONNECT_TIMEOUT_S
            while not client._subscribed.wait(0.05):  # in slices: the app may quit
                if self._pipes_closed or time.monotonic() > deadline:
                    raise TimeoutError("its pipe is there but nothing answers")
        except BaseException as exc:  # includes ToolClient's SystemExit
            if client is not None:
                try:
                    client.close()
                except Exception:
                    pass
            self._sink(
                "app", {"event": "unreachable", "source": source, "why": str(exc)}
            )
            return
        if self._pipes_closed:  # the app quit while this was connecting
            client.close()
            return
        self.clients[source] = client
        self._sink("app", {"event": "connected", "source": source})

    def shutdown(self) -> None:
        """Stop what this app started and release the pipes."""
        if self._pipes_closed:
            return
        self._pipes_closed = True
        for thread in self._connectors:  # they stop within a moment of the flag
            thread.join(timeout=1.0)
        for source, client in list(self.clients.items()):
            try:
                if source == "tts" and self.assistant is not None:
                    client.send_command("cancel")
                if source == "stt" and self.started_mic:
                    client.send_command("pause")
                client.unsubscribe()
                client.close()
            except Exception:
                pass

    # --- sending ---

    def _send(self, source: str, cmd: str, quiet: bool = False, **kwargs) -> None:
        client = self.clients.get(source)
        if client is None or source in self.down:
            return  # written to a dead pipe, a command would vanish silently
        if not quiet:
            detail = " ".join(f"{k}={self._short(v)}" for k, v in kwargs.items())
            self._tape(source, f"→ {cmd}", detail, outgoing=True)
        try:
            client.send_command(cmd, **kwargs)
        except OSError as exc:
            self._mark_down(source, f"cannot write to its pipe: {exc}")

    @staticmethod
    def _short(value) -> str:
        if isinstance(value, list):
            return f"[{len(value)}]"
        text = str(value)
        return text if len(text) <= 48 else f"{text[:45]}…"

    @_skip_if_closed
    def _tape(
        self, source: str, name: str, detail: str = "", outgoing: bool = False
    ) -> None:
        line = Text()
        line.append(
            datetime.now().astimezone().strftime("%H:%M:%S.%f")[:-3] + "  ", style="dim"
        )
        line.append(f"{source:<5}", style=SOURCE_STYLES.get(source, "white"))
        line.append(f"{name:<15}", style="bold dim" if outgoing else "bold")
        line.append(f" {detail}", style="dim" if outgoing else "")
        self.query_one("#tape", RichLog).write(line)

    # --- event dispatch (UI thread) ---

    def on_pipe_event(self, event: PipeEvent) -> None:
        try:
            self._dispatch(event)
        except NoMatches:
            pass  # an event that arrived while the app was closing

    def _dispatch(self, event: PipeEvent) -> None:
        source, msg = event.source, event.msg
        name = msg.get("event", "")
        if source in self.names:
            if source in self.down or source not in self.clients:
                return  # a late event from a connection that has been dropped
            self._last_seen[source] = time.monotonic()
            if name == "pong":
                return  # the health check's answer: nothing to show
        self._log_event(source, name, msg)
        handler = getattr(self, f"_on_{source}_{name}", None)
        if name == "state_changed" or name == "state":
            self._on_state(source, msg.get("state", ""))
        elif name == "error":
            self.notify(
                str(msg.get("message", "")), title=f"{source} error", severity="error"
            )
        elif handler is not None:
            handler(msg)
        self._render_all()

    def _log_event(self, source: str, name: str, msg: dict) -> None:
        if source == "stt" and name == "token":
            return  # the `speech` event that follows carries the same text
        if source == "chat" and name == "token" and not msg.get("done"):
            return  # summarised when the stream ends
        if name == "speech":
            if msg.get("words"):
                detail = f"words={len(msg['words'])} source={msg.get('words_source')}"
            else:
                detail = f"text=…{msg.get('text', '')[-34:]!r}"
        elif name in ("pipeline", "config", "components"):
            detail = ""
        else:
            detail = " ".join(
                f"{k}={self._short(v)}"
                for k, v in msg.items()
                if k not in ("event", "asr_words", "text", "abs_start", "abs_end")
            )
        self._tape(source, name, detail)

    def _on_app_connected(self, msg: dict) -> None:
        source = msg["source"]
        self._reconnecting.discard(source)
        self.down.discard(source)
        self._last_seen[source] = time.monotonic()
        self.states[source] = "connecting"
        self._send(source, "get_state", quiet=True)
        if source == "stt":
            self._asked_start = False  # open the microphone again
            self._send("stt", "get_pipeline", quiet=True)
        elif source == "tts":
            self._send("tts", "get_config", quiet=True)

    def _on_app_unreachable(self, msg: dict) -> None:
        source = msg["source"]
        self._reconnecting.discard(source)
        self._mark_down(source, msg.get("why", ""))

    # --- health ---

    def _check_health(self) -> None:
        """Ping every server; notice the ones that stopped answering."""
        now = time.monotonic()
        for source in self.names:
            if source in self.down:
                self._reconnect(source)
            elif source in self.clients:
                loading = self.states[source] == "loading"
                limit = LOADING_GRACE_S if loading else HEALTH_TIMEOUT_S
                if now - self._last_seen.get(source, now) > limit:
                    self._mark_down(source, f"no answer for {limit:.0f} s")
                else:
                    self._send(source, "ping", quiet=True)
        self._render_all()

    def _reconnect(self, source: str) -> None:
        if source in self._reconnecting or self._pipes_closed:
            return
        if not os.path.exists(tool_pipe_path(self.names[source])):
            return  # the server has not been started again yet
        self._reconnecting.add(source)
        thread = threading.Thread(
            target=self._connect_source,
            args=(source,),
            daemon=True,
            name=f"cockpit-reconnect-{source}",
        )
        self._connectors.append(thread)
        thread.start()

    def _mark_down(self, source: str, why: str) -> None:
        """A server went away: say so, and let go of whatever waited on it."""
        if source in self.down:
            return
        self.down.add(source)
        self.states[source] = "down"
        client = self.clients.pop(source, None)
        if client is not None:
            try:
                # If the server is only slow, not dead, this stops it writing
                # to a pipe that nobody reads any more.
                client.unsubscribe()
                client.close()
            except Exception:
                pass
        self._tape("app", "down", f"{source}: {why}")
        self.notify(
            f"The {source} server is down ({why}). Reconnecting when it is back.",
            title=f"{source} down",
            severity="error",
        )
        if source == "stt":
            self.pause = None
            self._ignoring_turn = False
            if self.user is not None:  # its speech_end will never come
                turn, self.user = self.user, None
                turn.status = "final"
                self._render_turn(turn)
        elif source == "chat":
            self._llm_streaming = False
            self._stale_streams = 0
            self._request_pending = False
            turn = self.assistant
            if turn is not None and not turn.llm_done:
                turn.llm_done = True  # no more tokens are coming
                turn.note = "chat server went down"
                if turn.text.strip():  # speak what there is of the reply
                    turn.entry = {"role": "assistant", "content": turn.text.strip()}
                    self.history.append(turn.entry)
                    self._send("tts", "flush")
                    self.set_timer(
                        NO_AUDIO_TIMEOUT_S, lambda gen=turn.gen: self._give_up(gen)
                    )
                    self._maybe_finish()
                else:
                    self._finish(turn)
        elif source == "tts":
            self._tts_speaking = False
            self._cuts.clear()
            turn = self.assistant
            if turn is not None:
                turn.note = "tts server went down"
                self._maybe_finish()
        self._render_all()

    def _on_state(self, source: str, state: str) -> None:
        self.states[source] = state
        if state == "stopping":
            self._mark_down(source, "it was stopped")
            return
        if source == "stt" and state not in MIC_OPEN_STATES and self.user is not None:
            # The microphone closed mid-turn and no speech_end came first.
            turn, self.user, self.pause = self.user, None, None
            turn.status = "final"
            self._render_turn(turn)
        # Open the microphone once, unless another client already has.
        if (
            source == "stt"
            and not self._asked_start
            and state not in ("connecting", "")
        ):
            self._asked_start = True
            if state not in MIC_OPEN_STATES:
                self.started_mic = True
                self._send("stt", "start")

    def _on_stt_pipeline(self, msg: dict) -> None:
        self.pipeline = msg.get("config") or {}
        aec = self.pipeline.get("aec")
        if aec and aec != "none" and not self._barge_in_chosen and not self.barge_in:
            # The STT server cancels the speakers' echo, so speech heard while
            # the agent talks is the user: let it interrupt.
            self.barge_in = True
            self._tape("app", "barge-in on", f"stt runs echo canceller '{aec}'")

    def _on_tts_config(self, msg: dict) -> None:
        self.tts_config = msg

    # --- STT: the user's turn ---

    def _on_stt_speech_start(self, _msg: dict) -> None:
        a = self.assistant
        if a is not None:
            heard_reply = a.exchange is not None and a.exchange.t_audio is not None
            if heard_reply and not self.barge_in:
                # Half-duplex: this is most likely the speakers, not the user.
                self._ignoring_turn = True
                return
            self._interrupt("barge-in")
        if self.user is not None:  # its speech_end never arrived
            self.user.status = "final"
            self._render_turn(self.user)
        self.pause = None
        self.user = self._add_turn("user")

    def _on_stt_speech(self, msg: dict) -> None:
        if self._ignoring_turn:
            return
        words = msg.get("words")
        turn = self.user
        if turn is not None:
            turn.text = msg.get("text") or turn.text
        elif words and self.last_user is not None:
            turn = self.last_user  # the forced aligner reports after the turn
        else:
            return
        if words:
            source = msg.get("words_source") or "asr"
            if source == "asr":
                turn.asr_words = words
            else:
                turn.shift_ms = mean_shift_ms(turn.asr_words, words)
            turn.words, turn.words_source = words, source
        self._render_turn(turn)

    def _on_stt_speech_pause(self, msg: dict) -> None:
        if not self._ignoring_turn:
            self.pause = msg

    def _on_stt_speech_resume(self, _msg: dict) -> None:
        self.pause = None

    def _on_stt_speech_end(self, msg: dict) -> None:
        if self._ignoring_turn:
            self._ignoring_turn = False
            return
        turn, self.user, self.pause = self.user, None, None
        if turn is None:
            return
        # Newer servers send the final text here; `speech` always has it too.
        turn.text = (msg.get("text") or turn.text).strip()
        turn.end = msg
        turn.status = "final"
        if not turn.words and msg.get("asr_words"):
            turn.words = turn.asr_words = msg["asr_words"]
            turn.words_source = "asr"
        if not turn.text:
            self._remove_turn(turn)  # a cough, or noise the recognizer ignored
            return
        self.last_user = turn
        self._render_turn(turn)
        self.history.append({"role": "user", "content": turn.text})
        if "chat" in self.down:
            # Kept in the history: the model sees it with the next turn.
            self._tape("app", "no reply", "the chat server is down")
            return
        self._begin_reply(msg)

    # --- chat: the reply ---

    def _begin_reply(self, end: dict) -> None:
        self._gen += 1
        turn = self._add_turn("assistant")
        turn.gen = self._gen
        turn.exchange = Exchange(
            endpoint_ms=end.get("endpoint_ms") or 0.0,
            flush_ms=end.get("flush_ms") or 0.0,
            reason=end.get("reason"),
            turn_prob=end.get("turn_prob"),
            t_end=time.monotonic(),
        )
        self.assistant = turn
        self._think = ThinkFilter()
        if self._stale_streams:
            # The chat server cannot cancel, and two streams to one client
            # would interleave. Ask once the interrupted one has drained.
            self._request_pending = True
            self._tape("app", "waiting", "for the interrupted generation to finish")
        else:
            self._request_reply()

    def _request_reply(self) -> None:
        self._request_pending = False
        self._llm_streaming = True
        self._send(
            "chat", "chat", messages=chat_messages(self.history, self.system_prompt)
        )

    def _on_chat_token(self, msg: dict) -> None:
        done = bool(msg.get("done"))
        if self._stale_streams:
            if done:
                self._stale_streams -= 1
                if not self._stale_streams and self._request_pending and self.assistant:
                    self._request_reply()
            return
        turn = self.assistant
        if turn is None or not self._llm_streaming:
            return
        if not done:
            turn.tokens += 1
            if turn.exchange.t_first_token is None:
                turn.exchange.t_first_token = time.monotonic()
            self._speak(turn, self._think.feed(msg.get("text", "")))
            return
        self._llm_streaming = False
        self._speak(turn, self._think.flush())
        self._send("tts", "flush")
        ms = 1000 * (
            (turn.exchange.t_first_token or time.monotonic()) - turn.exchange.t_end
        )
        self._tape(
            "chat", "token", f"done=True tokens={turn.tokens} first_token={ms:.0f}ms"
        )
        turn.llm_done = True
        if turn.text.strip():
            turn.entry = {"role": "assistant", "content": turn.text.strip()}
            self.history.append(turn.entry)
        self.set_timer(NO_AUDIO_TIMEOUT_S, lambda gen=turn.gen: self._give_up(gen))
        self._maybe_finish()

    def _speak(self, turn: Turn, text: str) -> None:
        if text:
            turn.text += text
            self._send("tts", "text", quiet=True, data=text)
            self._render_turn(turn)

    def _give_up(self, gen: int) -> None:
        """Nothing was spoken (e.g. the reply was empty): free the turn."""
        turn = self.assistant
        if turn is not None and turn.gen == gen and turn.exchange.t_audio is None:
            turn.note = "no audio"
            self._finish(turn)
            self._render_all()

    # --- TTS: the voice ---

    def _on_tts_speech_start(self, _msg: dict) -> None:
        self._tts_speaking = True
        turn = self.assistant
        if turn is not None and turn.exchange.t_audio is None and turn.tokens:
            turn.exchange.t_audio = time.monotonic()
            self.exchanges.append(turn.exchange)

    def _on_tts_speech_end(self, _msg: dict) -> None:
        self._tts_speaking = False
        self._maybe_finish()

    def _on_tts_cancelled(self, msg: dict) -> None:
        """The TTS server's answer to a barge-in: how much of the reply was heard.

        The model is then told what the user heard, not everything it wrote.
        """
        if not self._cuts:
            return
        turn = self._cuts.popleft()
        heard = msg.get("spoken_text")
        if heard is None:
            return  # no speakers on that server, or one that does not report it
        turn.heard = heard
        if turn.entry is not None:
            if heard:
                turn.entry["content"] = heard
            else:  # cut off before a word came out: the user heard no reply
                self.history[:] = [m for m in self.history if m is not turn.entry]
                turn.entry = None
        total = len(turn.text.split())
        self._tape("app", "heard", f"{len(heard.split())} of {total} words")
        if any(t is turn for t in self.turns):
            self._render_turn(turn)

    def _on_tts_tts_metrics(self, msg: dict) -> None:
        turn = self.assistant
        if turn is not None and turn.llm_done:
            turn.exchange.ttfa_ms = msg.get("ttfa_ms")
            turn.exchange.rtfx = msg.get("rtfx")
            turn.synth_done = True
            self._maybe_finish()

    def _maybe_finish(self) -> None:
        turn = self.assistant
        if (
            turn is not None
            and turn.llm_done
            and (turn.synth_done or "tts" in self.down)
            and not self._tts_speaking
        ):
            self._finish(turn)

    def _finish(self, turn: Turn) -> None:
        turn.status = "final"
        self.assistant = None
        self._render_turn(turn)

    def _interrupt(self, why: str) -> None:
        turn = self.assistant
        if turn is None:
            return
        self._send("tts", "cancel")
        if self._llm_streaming:
            self._llm_streaming = False
            self._stale_streams += 1
        self._request_pending = False
        self._cuts.append(turn)  # its `cancelled` will say how much was heard
        if turn.entry is None and turn.text.strip():
            turn.entry = {"role": "assistant", "content": turn.text.strip()}
            self.history.append(turn.entry)
        if turn.entry is not None:
            turn.entry["interrupted"] = True
        self.interruptions += 1
        turn.status = "interrupted"
        turn.note = why
        self._tts_speaking = False
        self.assistant = None
        if turn.text.strip():
            self._render_turn(turn)
        else:
            self._remove_turn(turn)  # interrupted before a word was said

    # --- actions ---

    def action_toggle_mic(self) -> None:
        if self.states["stt"] in MIC_OPEN_STATES:
            self._send("stt", "pause")
        else:
            self.started_mic = True
            self._send("stt", "start")

    def action_toggle_barge_in(self) -> None:
        self._barge_in_chosen = True
        self.barge_in = not self.barge_in
        self._render_all()

    def action_swap_turn(self) -> None:
        current = self.pipeline.get("turn") or "silence"
        target = self.turn_model if current == "silence" else "silence"
        self.notify(f"Swapping the turn detector to {target!r} on the live server…")
        self._send("stt", "set_pipeline", turn=target)

    def action_interrupt(self) -> None:
        self._interrupt("stopped")
        self._render_all()

    def action_replay(self) -> None:
        if self.last_user is not None and self.last_user.words:
            self._replay_t0 = time.monotonic()

    def action_clear(self) -> None:
        self._interrupt("cleared")
        for turn in self.turns:
            turn.widget.remove()
        self.turns.clear()
        self.history.clear()
        self.exchanges.clear()
        self.user = self.last_user = None
        self._render_all()

    # --- conversation widgets ---

    def _add_turn(self, role: str) -> Turn:
        widget = Static(classes="turn")
        turn = Turn(role=role, widget=widget)
        self.turns.append(turn)
        pane = self.query_one("#conversation")
        pane.mount(widget)
        self._render_turn(turn)
        pane.scroll_end(animate=False)
        return turn

    def _remove_turn(self, turn: Turn) -> None:
        if turn in self.turns:
            self.turns.remove(turn)
            turn.widget.remove()

    @_skip_if_closed
    def _render_turn(self, turn: Turn) -> None:
        body = Text()
        if turn.role == "user":
            label = Text("You", style="bold cyan")
            body.append(turn.text)
            if turn.status == "live":
                body.append(" ▌", style="cyan")
            elif turn.end:
                bits = [str(turn.end.get("reason") or "end")]
                if turn.end.get("turn_prob") is not None:
                    bits.append(f"p={turn.end['turn_prob']:.2f}")
                if turn.end.get("pauses"):
                    bits.append(f"held {turn.end['pauses']} pause(s) open")
                bits.append(f"endpoint {turn.end.get('endpoint_ms') or 0:.0f} ms")
                body.append("\n" + " · ".join(bits), style="dim")
        else:
            label = Text("Agent", style="bold magenta")
            said = turn.text.strip()
            if turn.heard is not None and said:
                # What the user heard, then the rest of the reply struck out.
                whole = " ".join(said.split())
                rest = whole[len(turn.heard) :] if whole.startswith(turn.heard) else ""
                body.append(turn.heard)
                body.append(rest or " …", style="dim strike")
            else:
                body.append(said or "…", style="" if said else "dim")
            if turn.status == "interrupted":
                body.append(f"  ⏹ {turn.note}", style="bold red")
            elif turn.exchange and turn.exchange.total_ms is not None:
                meta = f"voice-to-voice {turn.exchange.total_ms:.0f} ms"
                if turn.note:
                    meta += f" · {turn.note}"
                body.append("\n" + meta, style="dim")
            elif turn.note:
                body.append(f"\n{turn.note}", style="dim")
        row = Table.grid(padding=(0, 2))
        row.add_column(width=5)
        row.add_column(ratio=1)
        row.add_row(label, body)
        turn.widget.update(row)
        self.query_one("#conversation").scroll_end(animate=False)

    # --- panels ---

    def phase(self) -> str:
        if self.down:
            return "down"
        if self.user is not None:
            return "pause" if self.pause else "hearing"
        if self.assistant is not None:
            spoken = self.assistant.exchange.t_audio is not None
            return "speaking" if spoken else "thinking"
        state = self.states["stt"]
        if state in MIC_OPEN_STATES:
            return "listening"
        return "loading" if state in ("loading", "connecting") else "muted"

    def _tick(self) -> None:
        self._frame += 1
        try:
            self._render_banner()
            if self._replay_t0 is not None:
                self._render_words()
        except NoMatches:
            pass  # the timer can fire once more after the widgets are removed

    @_skip_if_closed
    def _render_all(self) -> None:
        self._render_banner()
        self._render_status()
        self._render_turn_panel()
        self._render_latency()
        self._render_words()

    def _meter(self, style: str) -> Text:
        """A small animated level meter."""
        f = self._frame
        return Text(
            "".join(BARS[(f * (i + 3) + i * i) % len(BARS)] for i in range(12)),
            style=style,
        )

    def _render_banner(self) -> None:
        phase = self.phase()
        out = Text()
        if phase == "down":
            names = " + ".join(s.upper() for s in self.names if s in self.down)
            out.append(f" ✕ {names} SERVER DOWN ", style="bold white on red")
            out.append("  reconnecting when it is back", style="dim")
        elif phase == "hearing":
            out.append(" ◉ YOU ARE SPEAKING ", style="bold black on cyan")
            out.append("  ")
            out.append_text(self._meter("cyan"))
        elif phase == "pause":
            prob = self.pause.get("turn_prob")
            out.append(" ⏸ PAUSE HELD OPEN ", style="bold black on yellow")
            shown = "n/a" if prob is None else f"{prob:.2f}"
            out.append(
                f"  turn model says p(finished) = {shown}; still your turn",
                style="yellow",
            )
        elif phase == "thinking":
            spinner = "⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏"[self._frame % 10]
            out.append(f" {spinner} THINKING ", style="bold black on magenta")
            if self._request_pending:
                out.append(
                    "  waiting for the interrupted reply to drain", style="magenta"
                )
        elif phase == "speaking":
            out.append(" ▶ AGENT SPEAKING ", style="bold black on green")
            out.append("  ")
            out.append_text(self._meter("green"))
            hint = "speak to interrupt" if self.barge_in else "press i to interrupt"
            out.append(f"  {hint}", style="dim")
        elif phase == "listening":
            out.append(" ● LISTENING ", style="bold black on bright_white")
            out.append("  say something", style="dim")
        elif phase == "loading":
            out.append(" ◌ LOADING ", style="bold black on grey70")
            out.append("  waiting for the STT server", style="dim")
        else:
            out.append(" ✕ MIC OFF ", style="bold white on red")
            out.append("  press m to listen", style="dim")
        if self.simulated:
            out.append("    SIMULATED: scripted user, no models", style="italic dim")
        self.query_one("#banner", Static).update(out)

    def _render_status(self) -> None:
        out = Text()
        for source in ("stt", "chat", "tts"):
            state = self.states[source]
            good = state not in ("connecting", "error", "loading", "stopping")
            colour = "red" if state == "down" else ("green" if good else "yellow")
            out.append("● ", style=colour)
            out.append(f"{source} ", style=f"bold {SOURCE_STYLES[source]}")
            out.append(f"{state}   ")
        p = self.pipeline
        if p:
            parts = [
                f"{k} {p[k]}"
                for k in ("aec", "asr", "vad", "turn", "denoiser", "isolator")
                if p.get(k)
            ]
            out.append("\n" + " → ".join(parts), style="bold")
        if self.tts_config:
            voice = self.tts_config.get("voice")
            out.append(f"   voice {self.tts_config.get('model')}/{voice}", style="dim")
        out.append("   barge-in ", style="dim")
        out.append(
            "on" if self.barge_in else "off",
            style="bold green" if self.barge_in else "bold red",
        )
        self.query_one("#status", Static).update(out)

    def _render_turn_panel(self) -> None:
        out = Text()
        detector = self.pipeline.get("turn") or "silence"
        out.append("detector  ", style="dim")
        out.append(f"{detector}\n", style="bold")
        if self.pause is not None:
            prob = self.pause.get("turn_prob") or 0.0
            threshold = self.pipeline.get("turn_threshold") or 0.5
            cells = 20
            filled = round(prob * cells)
            mark = round(threshold * cells)
            out.append("p(finished) ", style="dim")
            for i in range(cells):
                char = "│" if i == mark else ("█" if i < filled else "░")
                out.append(char, style="white" if i == mark else "yellow")
            out.append(f" {prob:.2f} < {threshold}\n")
            out.append(
                "The speaker went quiet, but the model judged the\nsentence unfinished. Still listening.",
                style="yellow",
            )
        else:
            turn = self.last_user
            if turn is None or not turn.end:
                out.append("Waiting for the first turn.", style="dim")
            else:
                e = turn.end
                reason = e.get("reason") or "end"
                out.append("last turn ended by ", style="dim")
                out.append(reason, style="bold")
                if e.get("turn_prob") is not None:
                    out.append(f"  p(finished) = {e['turn_prob']:.2f}")
                out.append("\n")
                rows = [
                    ("speech", "speech_ms"),
                    ("first token", "first_token_ms"),
                    ("endpoint", "endpoint_ms"),
                ]
                shown = [
                    f"{label} {e[key]:.0f}"
                    for label, key in rows
                    if e.get(key) is not None
                ]
                if shown:
                    out.append(" · ".join(shown) + " ms", style="dim")
                held = e.get("pauses") or 0
                out.append(
                    f"\npauses held open: {held}", style="yellow" if held else "dim"
                )
        out.append(f"\ninterruptions: {self.interruptions}", style="dim")
        self.query_one("#turn-panel", Static).update(out)

    def _render_latency(self) -> None:
        current = self.assistant.exchange if self.assistant else None
        ex = current or (self.exchanges[-1] if self.exchanges else None)
        if ex is None:
            self.query_one("#latency-panel", Static).update(
                Text("No turns yet.", style="dim")
            )
            return
        out = waterfall(ex)
        if ex.ttfa_ms is not None:
            out.append(f"\nTTS server: first audio {ex.ttfa_ms:.0f} ms", style="dim")
            if ex.rtfx:
                out.append(f", {ex.rtfx:g}× real time", style="dim")
        totals = [e.total_ms for e in self.exchanges if e.total_ms is not None][-24:]
        if len(totals) > 1:
            out.append(f"\n{sparkline(totals)}", style="green")
            out.append(
                f"  {len(totals)} turns, mean {sum(totals) / len(totals):.0f} ms",
                style="dim",
            )
        self.query_one("#latency-panel", Static).update(out)

    def _render_words(self) -> None:
        turn = self.user or self.last_user
        panel = self.query_one("#words-panel", Static)
        if turn is None or not turn.words:
            panel.update(Text("Word times appear here as you speak.", style="dim"))
            return
        words = turn.words
        t0 = words[0]["start"]
        upto = None
        if self._replay_t0 is not None:
            upto = time.monotonic() - self._replay_t0
            if upto > words[-1]["end"] - t0 + 0.4:
                self._replay_t0 = upto = None
        out = word_strip(words, width=44, upto=upto)
        out.append(f"\n0.00 s{'':<32}{words[-1]['end'] - t0:.2f} s\n", style="dim")
        for i, w in enumerate(words[-14:]):
            lit = upto is None or (w["start"] - t0) <= upto
            out.append(f"{w['start'] - t0:5.2f} ", style="dim")
            out.append(f"{w['word']:<15}", style="bold" if lit else "grey37")
            if i % 2:
                out.append("\n")
        out.append("\n" if len(words[-14:]) % 2 else "")
        out.append("source: ", style="dim")
        if turn.words_source == "aligner":
            out.append("forced aligner", style="bold green")
            if turn.shift_ms is not None:
                out.append(f" (starts moved {turn.shift_ms:.0f} ms avg)", style="dim")
        else:
            out.append("recognizer, live", style="bold cyan")
        if upto is not None:
            out.append("   ▶ replaying", style="bold yellow")
        panel.update(out)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Full-screen voice agent that visualises the STT → LLM → TTS pipeline."
    )
    parser.add_argument(
        "--simulate",
        action="store_true",
        help="scripted servers: no microphone or models",
    )
    parser.add_argument(
        "--speed", type=float, default=1.0, help="simulation speed (with --simulate)"
    )
    parser.add_argument("--stt", default="stt", help="STT tool name (default: stt)")
    parser.add_argument("--chat", default="chat", help="chat tool name (default: chat)")
    parser.add_argument("--tts", default="tts", help="TTS tool name (default: tts)")
    parser.add_argument(
        "--barge-in",
        action="store_true",
        help="let speech interrupt the agent (wear headphones, or run the STT "
        "server with --aec kalman, which turns this on by itself)",
    )
    parser.add_argument(
        "--turn-model",
        default="smart-turn",
        help="turn detector that `t` swaps in (default: smart-turn)",
    )
    parser.add_argument("--system", default=SYSTEM_PROMPT, help="system prompt")
    args = parser.parse_args(argv)

    world = None
    names = {"stt": args.stt, "chat": args.chat, "tts": args.tts}
    if args.simulate:
        from voice_sim import SimWorld

        world = SimWorld(speed=args.speed).start()
        names = world.names
    else:
        missing = [
            n for n in names.values() if not _is_fifo_connected_safe(tool_pipe_path(n))
        ]
        if missing:
            print("These servers are not running:", file=sys.stderr)
            for name in missing:
                print(f"  cpipe --serve {name}", file=sys.stderr)
            print("Or try the demo without them:  --simulate", file=sys.stderr)
            sys.exit(1)

    app = VoiceCockpit(
        names,
        barge_in=args.barge_in or args.simulate,
        turn_model=args.turn_model,
        system_prompt=args.system,
        simulated=args.simulate,
    )
    try:
        app.run()
    finally:
        app.shutdown()
        if world is not None:
            world.close()


def _is_fifo_connected_safe(path: str) -> bool:
    try:
        return _is_fifo_connected(path)
    except OSError:
        return False  # the pipe does not exist


if __name__ == "__main__":
    main()
