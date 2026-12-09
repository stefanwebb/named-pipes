"""
© 2025–2026, Stefan Webb. Some Rights Reserved.

Except where otherwise noted, this work is licensed under a
Creative Commons Attribution-ShareAlike 4.0 International License
https://creativecommons.org/licenses/by-sa/4.0/deed.en

Scripted stand-ins for the STT, chat and TTS servers.

They speak the same protocol as the real servers over real FIFOs, but use no
microphone, speakers or models: a scripted "user" talks, a canned "LLM"
answers and a silent "TTS" paces the reply in real time. ``voice_cockpit.py
--simulate`` uses them so the demo runs anywhere; run this file on its own to
poke at them with ``cpipe``::

    python src/examples/voice_sim.py        # /tmp/tool-sim-stt, -sim-chat, -sim-tts
    cpipe sim-stt get_pipeline
    cpipe sim-stt set_pipeline -j '{"turn": "silence"}'

The script shows each pipeline feature once: word timings, a mid-turn pause
that the turn model holds open, and a barge-in. Switch the turn detector to
``silence`` and the same pause splits the turn in two.
"""

from __future__ import annotations

import itertools
import threading
import time
from collections.abc import Callable
from typing import Self

from named_pipes.paths import tool_pipe_path
from named_pipes.tools.server import ToolServer

#: (first half, second half or None, seconds of assistant speech before the
#: user barges in or None). A second half means the user pauses mid-sentence.
SCRIPT: list[tuple[str, str | None, float | None]] = [
    ("Hey, what can this pipeline actually do?", None, None),
    ("Can you remind me to", "call the vet at four?", None),
    ("How does it know when I have finished talking?", None, None),
    ("Hang on, just give me the short version.", None, 2.2),
    ("Perfect, thanks.", None, None),
]

#: Canned replies, matched on a substring of the last user message.
REPLIES: list[tuple[str, str]] = [
    (
        "what can",
        (
            "I'm three small servers talking over named pipes. One listens, one "
            "thinks and one speaks, and all three stay loaded, so I answer fast."
        ),
    ),
    ("vet", "Done. I'll remind you to call the vet at four."),
    ("remind me to", "Remind you to do what?"),
    (
        "finished talking",
        (
            "A voice activity detector hears when you go quiet. Then a small "
            "end-of-turn model reads the pause and decides whether you are done "
            "or only thinking. If you are only thinking, I keep listening instead "
            "of cutting in, and the transcript stays in one piece. When the model "
            "is confident that you have finished, the turn ends and I answer. "
            "The recognizer also reports a time for every word as you speak."
        ),
    ),
    (
        "short version",
        "Short version: I wait until you have finished, and I stop when you interrupt.",
    ),
    ("thanks", "Any time."),
]
FALLBACK = "Sorry, I only caught part of that. Could you say it again?"

TURN_DETECTORS = {
    "silence": "Silence-only endpointing: the turn ends after max_silence_ms.",
    "smart-turn": "Scripted stand-in for an end-of-turn model.",
}
MAX_SILENCE_MS = 700  # endpoint delay with turn="silence"
PAUSE_MS = 200  # silence before the turn model is asked
MID_TURN_PAUSE_S = 1.3  # how long the scripted user stops mid-sentence
#: Real seconds the scripted user always allows a client to react, however
#: fast the script runs: a client works in real time, not simulated time.
REACTION_FLOOR_S = 5.0


class _SimServer(ToolServer):
    """ToolServer whose sends are safe from several threads, at a set speed."""

    def __init__(self, name: str, description: str, speed: float):
        self._io_lock = threading.RLock()
        self._closing = False
        self._speed = speed
        self._halt = threading.Event()
        super().__init__(name, description=description, help_text=description)

    def send_message(self, data: str, pid: int | None = None):
        with self._io_lock:
            if not self._closing:
                super().send_message(data, pid)

    def subscribe(self, pid: int, filepath: str | None = None):
        with self._io_lock:
            super().subscribe(pid, filepath)

    def unsubscribe(self, pid: int):
        with self._io_lock:
            if pid in self._subscribers:
                super().unsubscribe(pid)

    def _sleep(self, seconds: float) -> bool:
        """Sleep in simulated time. True if the server is closing."""
        return self._halt.wait(seconds / self._speed)

    def close(self):
        self._halt.set()
        with self._io_lock:  # let a send in flight finish, then refuse new ones
            self._closing = True
        # Not under the lock: closing joins the listener thread, which may be
        # inside a handler that is waiting to send.
        super().close()


class _State:
    """Duck-typed stand-in for the servers' state enums."""

    def __init__(self, value: str):
        self.value = value


# ---------------------------------------------------------------------------
# STT
# ---------------------------------------------------------------------------


class SimSTT(_SimServer):
    """Emits the STT server's events for utterances passed to :meth:`say`."""

    def __init__(self, name: str = "sim-stt", speed: float = 1.0):
        super().__init__(name, "👂 Scripted speech-to-text stand-in.", speed)
        self.turn = "smart-turn"
        self.listening = threading.Event()
        self.turns = 0
        #: ``time.monotonic()`` when the last turn ended.
        self.last_end = 0.0
        self.set_state(_State("ready"))
        for cmd in (
            "start",
            "pause",
            "get_pipeline",
            "set_pipeline",
            "list_components",
            "list_devices",
            "get_device",
            "set_device",
            "get_stats",
        ):
            self.handler(cmd)(getattr(self, f"_handle_{cmd}"))

    def _list_interfaces(self) -> list[str]:
        return [*super()._list_interfaces(), "stt"]

    # --- commands ---

    def _handle_start(self, _msg, _pid):
        self.listening.set()
        self.set_state(_State("listening"))

    def _handle_pause(self, _msg, _pid):
        self.listening.clear()
        self.set_state(_State("paused"))

    def _config(self) -> dict:
        return {
            "asr": "sim-asr",
            "vad": "sim-vad",
            "turn": self.turn,
            "denoiser": None,
            "isolator": None,
            "pause_ms": PAUSE_MS,
            "max_silence_ms": MAX_SILENCE_MS,
            "turn_threshold": 0.5,
        }

    def _handle_get_pipeline(self, _msg, pid):
        cfg = self._config()
        described = {k: {"name": cfg[k]} for k in ("asr", "vad", "turn")}
        self.send_event("pipeline", pid, pipeline=described, config=cfg, loaded=True)

    def _handle_set_pipeline(self, msg, pid):
        turn = msg.get("turn", self.turn)
        if turn not in TURN_DETECTORS:
            self.send_event(
                "error", pid, message=f"set_pipeline: unknown turn component {turn!r}"
            )
            return
        was_listening = self.listening.is_set()
        self.listening.clear()
        self.set_state(_State("loading"))
        self._sleep(0.4)  # "load" the new component
        self.turn = turn
        self.set_state(_State("ready"))
        self._handle_get_pipeline({}, pid)
        if was_listening:
            self._handle_start({}, pid)

    def _handle_list_components(self, msg, pid):
        cat = {
            "asr": {"sim-asr": {"description": "Scripted recognizer."}},
            "vad": {"sim-vad": {"description": "Scripted voice activity detector."}},
            "turn": {k: {"description": v} for k, v in TURN_DETECTORS.items()},
        }
        kind = msg.get("kind")
        self.send_event(
            "components", pid, components={kind: cat[kind]} if kind in cat else cat
        )

    def _handle_list_devices(self, _msg, pid):
        self.send_event(
            "devices",
            pid,
            devices=[{"index": 0, "name": "Scripted user", "channels": 1}],
        )

    def _handle_get_device(self, _msg, pid):
        self.send_event("device", pid, device=0)

    def _handle_set_device(self, _msg, pid):
        self.send_event("device", pid, device=0)

    def _handle_get_stats(self, _msg, pid):
        self.send_event("stats", pid, stats={"turns": self.turns})

    # --- scripted speech ---

    def say(self, first: str, second: str | None = None) -> None:
        """Speak one sentence, pausing between *first* and *second*.

        With a turn model the pause is reported as ``speech_pause`` and the
        turn carries on. With ``turn="silence"`` the pause outlasts
        ``max_silence_ms``, so the sentence is split into two turns.
        """
        if second is None:
            self._turn([first], final=True)
        elif self.turn == "silence":
            self._turn([first], final=False)
            if not self._sleep(MID_TURN_PAUSE_S - MAX_SILENCE_MS / 1000):
                self._turn([second], final=True)
        else:
            self._turn([first, second], final=True)

    def _turn(self, parts: list[str], final: bool) -> None:
        if not self.listening.is_set() or self._halt.is_set():
            return
        uses_model = self.turn != "silence"
        t0 = time.time()
        clock = 0.0  # seconds of simulated audio since the turn started
        text = ""
        words: list[dict] = []
        pauses = 0
        first_token_ms = None
        cut = False  # the microphone was closed mid-turn
        self.set_state(_State("transcribing"))
        self.send_event("speech_start")
        for n, part in enumerate(parts):
            if n:  # the speaker stops mid-sentence
                if self._sleep(PAUSE_MS / 1000 + 0.06):
                    return
                pauses += 1
                self.send_event("speech_pause", turn_prob=0.17, silence_ms=PAUSE_MS)
                if self._sleep(MID_TURN_PAUSE_S - PAUSE_MS / 1000 - 0.06):
                    return
                clock += MID_TURN_PAUSE_S
                self.send_event("speech_resume")
            for word in part.split():
                duration = 0.09 + 0.05 * len(word)
                if self._sleep(duration + 0.07):
                    return
                if not self.listening.is_set():
                    cut = True
                    break
                words.append(
                    {
                        "word": word,
                        "start": round(t0 + clock, 3),
                        "end": round(t0 + clock + duration, 3),
                    }
                )
                clock += duration + 0.07
                if first_token_ms is None:
                    first_token_ms = round(1000 * clock) + 130
                delta = word if not text else f" {word}"
                text += delta
                self.send_event("token", text=delta)
                self.send_event("speech", text=text)
                self.send_event(
                    "speech", text=text, words=list(words), words_source="asr"
                )
            if cut:
                break
        speech_ms = max(0, round(1000 * (clock - 0.07)))
        flush_ms = 38.0
        if cut:
            # Like the real server: what was captured is still transcribed.
            reason, prob, endpoint_ms = "stream_end", None, 0
        else:
            reason = "turn_model" if uses_model else "silence"
            prob = (0.94 if final else 0.61) if uses_model else None
            # The silence the user sits through before the endpoint decision.
            endpoint_ms = PAUSE_MS + 60 if uses_model else MAX_SILENCE_MS
            if self._sleep((endpoint_ms + flush_ms) / 1000):
                return
        self.turns += 1
        self.last_end = time.monotonic()  # before the event: a reply comes after
        self.send_event(
            "speech_end",
            reason=reason,
            turn_prob=prob,
            text=text,
            abs_start=round(t0, 3),
            abs_end=round(t0 + clock + endpoint_ms / 1000, 3),
            speech_ms=speech_ms,
            endpoint_ms=endpoint_ms,
            first_token_ms=first_token_ms,
            flush_ms=flush_ms,
            asr_compute_ms=round(0.08 * speech_ms, 1),
            turn_compute_ms=11.5 * (pauses + 1) if uses_model else 0.0,
            pauses=pauses,
            asr_words=list(words),
        )
        if cut:
            return
        self.set_state(_State("listening"))
        # A forced aligner reports back after the turn, nudging the times.
        threading.Thread(
            target=self._refine, args=(text, words), daemon=True, name="sim-align"
        ).start()

    def _refine(self, text: str, words: list[dict]) -> None:
        if self._sleep(0.45):
            return
        refined = [
            {
                "word": w["word"],
                "start": round(w["start"] + 0.012 * ((i % 5) - 2), 3),
                "end": round(w["end"] + 0.045 + 0.008 * (i % 3), 3),
            }
            for i, w in enumerate(words)
        ]
        self.send_event("speech", text=text, words=refined, words_source="aligner")


# ---------------------------------------------------------------------------
# Chat
# ---------------------------------------------------------------------------


def canned_reply(messages: list[dict]) -> str:
    last = next(
        (m.get("content", "") for m in reversed(messages) if m.get("role") == "user"),
        "",
    ).lower()
    return next((reply for key, reply in REPLIES if key in last), FALLBACK)


class SimChat(_SimServer):
    """Streams a canned reply as ``token`` events, like the chat server."""

    def __init__(self, name: str = "sim-chat", speed: float = 1.0):
        super().__init__(name, "🤖 Scripted chat stand-in.", speed)
        self.set_state(_State("idle"))
        self.handler("chat")(self._handle_chat)
        self.handler("chat_blocking")(self._handle_chat_blocking)

    def _list_interfaces(self) -> list[str]:
        return [*super()._list_interfaces(), "chat"]

    def _get_config(self) -> dict:
        return {"model": "canned-replies", "backend": "script"}

    def _handle_chat(self, msg, pid):
        reply = canned_reply(msg.get("messages", []))

        def run():
            self.set_state(_State("inferring"))
            if self._sleep(0.24):  # time to first token
                return
            for n, word in enumerate(reply.split()):
                self.send_event(
                    "token", pid, text=word if n == 0 else f" {word}", done=False
                )
                if self._sleep(0.035):
                    return
            self.send_event("token", pid, text="", done=True)
            self.set_state(_State("idle"))

        threading.Thread(target=run, daemon=True, name="sim-chat").start()

    def _handle_chat_blocking(self, msg, pid):
        self.send_event("reply", pid, text=canned_reply(msg.get("messages", [])))


# ---------------------------------------------------------------------------
# TTS
# ---------------------------------------------------------------------------


class _Utterance:
    def __init__(self, uid: str):
        self.uid = uid
        self.text = ""
        self.flushed = False
        self.started = time.monotonic()
        self.heard = 0  # words spoken to the end


class SimTTS(_SimServer):
    """Paces replies in real time without making a sound.

    Supports ``text``, ``flush``, ``speak``, ``cancel``, ``is_speaking`` and
    ``get_metrics`` with the real server's events.
    """

    WORDS_PER_S = 3.2
    TTFA_S = 0.19

    def __init__(self, name: str = "sim-tts", speed: float = 1.0):
        super().__init__(name, "💬 Scripted text-to-speech stand-in.", speed)
        self._lock = threading.RLock()
        self._uids = itertools.count(1)
        self._utt: _Utterance | None = None
        self._last_metrics: dict | None = None
        self.speaking = threading.Event()
        #: ``time.monotonic()`` when the last utterance started playing.
        self.last_start = 0.0
        self.set_state(_State("idle"))
        for cmd in ("text", "flush", "speak", "cancel", "is_speaking", "get_metrics"):
            self.handler(cmd)(getattr(self, f"_handle_{cmd}"))

    def _list_interfaces(self) -> list[str]:
        return [*super()._list_interfaces(), "tts"]

    def _get_config(self) -> dict:
        return {
            "model": "sim-voice",
            "backend": "script",
            "voice": "silent",
            "lang": "en",
            "speed": 1.0,
            "play_audio": False,
        }

    def _feed(self, text: str, uid: str | None = None) -> _Utterance:
        with self._lock:
            if self._utt is None:
                self._utt = _Utterance(uid or f"u{next(self._uids)}")
                self.set_state(_State("synthesizing"))
                threading.Thread(
                    target=self._play, args=(self._utt,), daemon=True, name="sim-tts"
                ).start()
            self._utt.text += text
            return self._utt

    def _handle_text(self, msg, _pid):
        token = msg.get("data", msg.get("text", ""))
        if token:
            self._feed(str(token))

    def _handle_flush(self, _msg, _pid):
        with self._lock:
            if self._utt is not None:
                self._utt.flushed = True

    def _handle_speak(self, msg, pid):
        text = str(msg.get("data", msg.get("text", "")))
        if not text.strip():
            return
        with self._lock:
            if self._utt is not None:  # a streamed utterance is still open
                self._handle_cancel({}, None)
            utt = self._feed(text, msg.get("id"))
            utt.flushed = True
        self.send_event("speaking", pid, utterance_id=utt.uid)

    def _handle_cancel(self, _msg, pid):
        with self._lock:
            utt, self._utt = self._utt, None
            was_speaking = self.speaking.is_set()
            self.speaking.clear()
        uid = utt.uid if utt else None
        # Like the real server: how much of the utterance was heard.
        words = utt.text.split()[: utt.heard] if utt else []
        heard = {
            "played_s": round(len(words) / self.WORDS_PER_S, 3),
            "spoken_text": " ".join(words),
        }
        if was_speaking:
            self.send_event("speech_end", utterance_id=uid, interrupted=True, **heard)
        self.set_state(_State("idle"))
        if pid is not None:
            self.send_event("cancelled", pid, utterance_id=uid, **heard)

    def _handle_is_speaking(self, _msg, pid):
        self.send_event("is_speaking", pid, speaking=self.speaking.is_set())

    def _handle_get_metrics(self, _msg, pid):
        self.send_event("metrics", pid, metrics=self._last_metrics)

    def _play(self, utt: _Utterance) -> None:
        """Speak *utt* word by word until it is flushed and exhausted."""
        if self._sleep(self.TTFA_S):
            return
        spoken = 0
        started = False
        reported = False
        while True:
            with self._lock:
                if self._utt is not utt:
                    return  # cancelled
                words = utt.text.split()
                flushed = utt.flushed
                # Until the flush, the last word may still be growing.
                ready = len(words) if flushed else len(words) - 1
                if spoken < ready and not started:
                    started = True
                    # In this order: once `last_start` moves, `speaking` is
                    # already set, so a waiter never sees the gap between them.
                    self.speaking.set()
                    self.last_start = time.monotonic()
                    self.send_event("speech_start", utterance_id=utt.uid)
                if flushed and not reported:
                    reported = True
                    audio_s = len(words) / self.WORDS_PER_S
                    self._last_metrics = {
                        "utterance_id": utt.uid,
                        "model": "sim-voice",
                        "backend": "script",
                        "ttfa_ms": round(1000 * self.TTFA_S, 1),
                        "audio_s": round(audio_s, 3),
                        "synth_s": round(audio_s / 14, 3),
                        "rtfx": 14.0,
                        "segments": max(1, utt.text.count(".")),
                        "chunks": len(words),
                    }
                    self.send_event("tts_metrics", **self._last_metrics)
                    self.set_state(_State("idle"))
                if flushed and spoken >= ready:
                    self._utt = None
                    if started:
                        self.speaking.clear()
                        self.send_event(
                            "speech_end", utterance_id=utt.uid, interrupted=False
                        )
                    return
            if spoken < ready:
                spoken += 1
                if self._sleep(1 / self.WORDS_PER_S):
                    return
                utt.heard = spoken  # that word has been said in full
            elif self._sleep(0.02):
                return


# ---------------------------------------------------------------------------
# The three servers plus the scripted user
# ---------------------------------------------------------------------------


class SimWorld:
    """Runs the three stand-in servers and a scripted user in this process.

    *speed* scales simulated time (4.0 runs four times faster). With
    ``loop=False`` the script plays once and :attr:`finished` is set.
    """

    def __init__(self, prefix: str = "sim-", speed: float = 1.0, loop: bool = True):
        self.speed = speed
        self.loop = loop
        self.stt = SimSTT(f"{prefix}stt", speed)
        self.chat = SimChat(f"{prefix}chat", speed)
        self.tts = SimTTS(f"{prefix}tts", speed)
        self.names = {
            "stt": f"{prefix}stt",
            "chat": f"{prefix}chat",
            "tts": f"{prefix}tts",
        }
        self.finished = threading.Event()
        self._halt = threading.Event()
        self._user = threading.Thread(
            target=self._run_user, daemon=True, name="sim-user"
        )

    def start(self) -> Self:
        for server in (self.stt, self.chat, self.tts):
            server.listen()
        self._user.start()
        return self

    def close(self) -> None:
        self._halt.set()
        for server in (self.stt, self.chat, self.tts):
            server._halt.set()
        if self._user.is_alive():
            self._user.join(timeout=5)
        for server in (self.stt, self.chat, self.tts):
            server.close()

    def __enter__(self) -> Self:
        return self.start()

    def __exit__(self, *_):
        self.close()

    def _sleep(self, seconds: float) -> bool:
        return self._halt.wait(seconds / self.speed)

    def _wait(self, condition: Callable[[], bool], timeout: float) -> bool:
        """Wait until *condition* holds. False on timeout or shutdown.

        *timeout* is in simulated seconds, but is never shorter than
        ``REACTION_FLOOR_S`` of real time: what is waited for depends on a
        client, which does not react faster because the script runs faster.
        """
        deadline = time.monotonic() + max(timeout / self.speed, REACTION_FLOOR_S)
        while not condition():
            if self._halt.is_set() or time.monotonic() > deadline:
                return False
            time.sleep(0.01)
        return True

    def _answer_started(self) -> bool:
        """The assistant has begun speaking its reply to the user's last turn."""
        return self.tts.last_start > self.stt.last_end

    def _silent(self) -> bool:
        return not self.tts.speaking.is_set()

    def _run_user(self) -> None:
        while not self._halt.is_set():
            # Wait for a client to send `start`.
            if not self._wait(self.stt.listening.is_set, timeout=3600):
                return
            if self._sleep(1.2):
                return
            for i, (first, second, barge_after) in enumerate(SCRIPT):
                if not self._wait(self.stt.listening.is_set, timeout=3600):
                    return
                if barge_after is not None:
                    # Talk over the previous answer once it is under way.
                    self._wait(self._answer_started, timeout=8)
                    if self._sleep(barge_after):
                        return
                self.stt.say(first, second)
                if self._halt.is_set():
                    return
                if SCRIPT[(i + 1) % len(SCRIPT)][2] is None:
                    # Listen to the whole answer, then take a breath.
                    # An earlier answer still playing, or just cancelled by
                    # a barge-in, is not the answer to this turn.
                    self._wait(self._answer_started, timeout=6)
                    self._wait(self._silent, timeout=60)
                    if self._sleep(1.0):
                        return
            if not self.loop:
                self.finished.set()
                return
            if self._sleep(4.0):
                return


def main() -> None:
    with SimWorld() as world:
        paths = ", ".join(tool_pipe_path(n) for n in world.names.values())
        print(f"Scripted servers on {paths}. Ctrl+C to quit.")
        print(
            "The scripted user starts talking once a client sends `start` to the STT."
        )
        try:
            threading.Event().wait()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
