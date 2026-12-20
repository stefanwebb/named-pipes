"""
© 2025–2026, Stefan Webb. Some Rights Reserved.

Except where otherwise noted, this work is licensed under a
Creative Commons Attribution-ShareAlike 4.0 International License
https://creativecommons.org/licenses/by-sa/4.0/deed.en

TTSServer — a named-pipe server that streams TTS audio in real time.

Pipeline:
    text / speak  → [normaliser + chunker] → SynthesisWorker (owner thread)
                  → backend.synthesize()   → audio player (speakers)
                                           → "audio" events (PCM to clients)
                           speakers ──────→ playback ring (shared memory)

What the speakers play is also published to a shared-memory ring
(``/tmp/tool-NAME.playback.ring``, see ``named_pipes.pipes.ring``), which is
how the STT server's echo canceller knows what to remove from the microphone.

The server is a protocol front end. Synthesis runs behind a pluggable
backend (``named_pipes.tts.backends``) chosen from the model catalogue
(``named_pipes.tts.catalog``): mlx-audio models (Kokoro, Phonon, Qwen3-TTS,
Voxtral, Ming, Breeze, Drama 3 …), Kyutai Pocket TTS on the CPU, vLLM-Omni
on Linux, or a test-tone backend.

Commands (in addition to ToolServer builtins):
    text, flush, speak, cancel, set_voice, list_voices, clone_voice,
    set_output, is_speaking, get_metrics, list_models, get_playback_ring
See HELP.md for the wire format.
"""

from __future__ import annotations

import base64
import itertools
import logging
import threading
import time
from dataclasses import dataclass, field
from enum import Enum

import numpy as np
from pydantic import BaseModel, field_validator, model_validator

from named_pipes import models
from named_pipes.pipes.ring import SharedAudioRing, ring_path
from named_pipes.tools.model_server import ModelServer
from named_pipes.tts.audio import NullPlayer, SpeakerPlayer
from named_pipes.tts.backends import create_backend
from named_pipes.tts.backends.base import AudioChunk, SynthesisRequest, TTSBackend
from named_pipes.tts.catalog import (
    COMMERCIAL_YES,
    DEFAULT_MODEL,
    list_models,
    resolve_model,
)
from named_pipes.tts.chunker import TextChunker
from named_pipes.tts.normalize import is_english, normalize_for_speech
from named_pipes.tts.worker import Segment, SegmentStats, SynthesisWorker

log = logging.getLogger(__name__)


class TTSState(Enum):
    LOADING = "loading"
    IDLE = "idle"
    SYNTHESIZING = "synthesizing"
    ERROR = "error"


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------


class TTSConfig(BaseModel):
    name: str = "tts"
    description: str = "💬 Real-time text-to-speech server over a named pipe."
    # Catalogue alias ("kokoro", "phonon", "pocket", "qwen3-tts", …) or the
    # Hugging Face id of one. Only models the model registry lists
    # (``cpipe --models tts``) are loaded.
    model: str = DEFAULT_MODEL
    # Load a model the registry does not list: any other Hugging Face id runs
    # through mlx-audio's generic loader.
    allow_unvetted: bool = False
    # Deprecated: older configs set the Hugging Face id here.
    model_id: str | None = None
    voice: str | None = None  # None = the model's default voice
    lang: str | None = None  # e.g. "en", "en-gb", "fr"; None = model default
    speed: float = 1.0
    # Output device rate. None = the model's native rate.
    sample_rate: int | None = None
    blocksize: int = 1024
    play_audio: bool = True  # False: no speakers (PCM-over-pipe or headless)
    output_device: int | str | None = None
    # Publish what the speakers play to a shared-memory ring, so an echo
    # canceller (STTConfig(aec="kalman")) can remove it from the microphone.
    playback_ring: bool = True
    playback_ring_seconds: float = 10.0  # audio the ring holds
    isolate: bool = False  # run the model in a child process
    warmup: bool = True
    normalize: bool = True  # strip markdown/URLs; spell out numbers (English)
    first_chunk_min_words: int = 6  # release the first clause early; 0 = off
    max_chunk_chars: int = 250
    idle_flush_ms: int = 0  # speak a pending first chunk after this pause; 0 = off
    streaming_interval: float | None = None  # seconds per streamed chunk
    generate_kwargs: dict = {}  # passed to the model's generate()
    backend_options: dict = {}  # e.g. {"base_url": ...} for vllm-omni
    verbose: bool = True

    @field_validator("voice", "lang", "model_id", mode="before")
    @classmethod
    def _blank_is_none(cls, v):
        return None if isinstance(v, str) and not v.strip() else v

    @model_validator(mode="after")
    def _apply_legacy_model_id(self):
        if self.model_id:
            self.model = self.model_id
        return self

    @model_validator(mode="after")
    def _listed_model(self):
        models.resolve(
            "tts", "model", self.model.strip(), allow_unvetted=self.allow_unvetted
        )
        return self


@dataclass
class SpokenPart:
    """One chunk of an utterance's text and the audio made from it so far."""

    text: str
    audio_s: float = 0.0
    #: The whole chunk has been synthesised, so ``audio_s`` is its full length.
    done: bool = False


#: Speaking rate assumed for a chunk still being synthesised when no finished
#: chunk of the utterance gives a measured one (characters per second).
_DEFAULT_CHARS_PER_S = 15.0


def spoken_text(parts: list[SpokenPart], played_s: float) -> str:
    """The text of *parts* whose audio fits in the first *played_s* seconds.

    Chunks played to the end count whole. The chunk that was playing is cut in
    proportion to its audio and then back to the last whole word, since a word
    half heard was not understood. Within a chunk this is an estimate: speech
    does not spend equal time on every character.
    """
    measured = [p for p in parts if p.done and p.audio_s > 0]
    rate = (
        sum(len(p.text) for p in measured) / sum(p.audio_s for p in measured)
        if measured
        else _DEFAULT_CHARS_PER_S
    )
    heard: list[str] = []
    left = played_s
    for part in parts:
        # A chunk still being synthesised is longer than its audio so far.
        total = part.audio_s if part.done else max(part.audio_s, len(part.text) / rate)
        if total <= 0:
            continue
        if left >= total:
            heard.append(part.text.strip())
            left -= total
            continue
        text = part.text
        cut = int(len(text) * left / total)
        head = text[:cut]
        if head and not head[-1].isspace() and not text[cut].isspace():
            head = head[: len(head) - len(head.split()[-1])]  # drop the split word
        heard.append(head.strip())
        break
    return " ".join(h for h in heard if h)


@dataclass
class _Utterance:
    started: float
    first_audio: float | None = None
    audio_s: float = 0.0
    synth_s: float = 0.0
    chunks: int = 0
    segments: int = 0
    #: The text of each submitted chunk as the client sent it, in order.
    texts: list[str] = field(default_factory=list)
    #: One entry per chunk that has produced audio, in playing order.
    parts: list[SpokenPart] = field(default_factory=list)
    _part_segment: object = None  # the Segment the last part belongs to


def _pcm_to_b64(pcm: np.ndarray) -> str:
    s16 = (np.clip(pcm, -1.0, 1.0) * 32767.0).astype("<i2")
    return base64.b64encode(s16.tobytes()).decode("ascii")


# ---------------------------------------------------------------------------
# TTSServer
# ---------------------------------------------------------------------------


class TTSServer(ModelServer):
    """Named-pipe TTS server with pluggable backends.

    Pass *backend* to inject a ready-made (unloaded) backend, e.g. in tests;
    otherwise one is created from ``config.model``.
    """

    kind = "tts"
    registry_server = "tts"
    loading_state = TTSState.LOADING
    ready_state = TTSState.IDLE
    error_state = TTSState.ERROR

    def __init__(
        self, config: TTSConfig | None = None, backend: TTSBackend | None = None
    ):
        config = config or TTSConfig()
        super().__init__(
            config.name, description=config.description, verbose=config.verbose
        )
        self.config = config
        self.profile = resolve_model(config.model)
        #: The model's entry in the model registry; None for an unlisted one.
        self._entry = models.find("tts", "model", config.model.strip())
        self._voice = config.voice
        self._lang = config.lang
        self._speed = config.speed

        self._lock = threading.RLock()
        self._chunker = TextChunker(
            first_min_words=config.first_chunk_min_words,
            max_chars=config.max_chunk_chars,
        )
        self._uid_counter = itertools.count(1)
        self._current_uid: str | None = None
        self._utterances: dict[str, _Utterance] = {}
        #: Spoken parts by utterance id, kept until the audio has been played.
        self._parts: dict[str, list[SpokenPart]] = {}
        self._pcm_subscribers: set[int] = set()
        self._last_metrics: dict | None = None
        self._idle_timer: threading.Timer | None = None
        self._is_speaking = False
        self._ring: SharedAudioRing | None = None

        for cmd, fn in {
            "text": self._handle_text,
            "flush": self._handle_flush,
            "speak": self._handle_speak,
            "cancel": self._handle_cancel,
            "set_voice": self._handle_set_voice,
            "list_voices": self._handle_list_voices,
            "clone_voice": self._handle_clone_voice,
            "set_output": self._handle_set_output,
            "is_speaking": self._handle_is_speaking,
            "get_metrics": self._handle_get_metrics,
            "get_playback_ring": self._handle_get_playback_ring,
        }.items():
            self.handler(cmd)(fn)

        if self.profile.commercial != COMMERCIAL_YES:
            self._log(
                f"Licence for '{self.profile.alias}': {self.profile.license}. "
                "Check it allows your use before shipping.",
                force=True,
            )

        self._player = (
            SpeakerPlayer(
                self._on_speech_start,
                self._on_speech_end,
                blocksize=config.blocksize,
                device=config.output_device,
            )
            if config.play_audio
            else NullPlayer(self._on_speech_start, self._on_speech_end)
        )

        options = dict(config.backend_options)
        options.setdefault("lang", config.lang)
        options.setdefault("warmup", config.warmup)
        if config.generate_kwargs:
            options["generate_kwargs"] = config.generate_kwargs
        if config.streaming_interval:
            options["streaming_interval"] = config.streaming_interval
        self._backend = backend or create_backend(
            self.profile, options=options, isolate=config.isolate
        )

        self._set_tts_state(TTSState.LOADING)
        self._announce_models()
        self._log(f"Loading model {self.profile.hub_id!r} ({self._backend.name})…")
        self._worker = SynthesisWorker(
            self._backend,
            on_chunk=self._on_chunk,
            on_segment_start=self._on_segment_start,
            on_segment_done=self._on_segment_done,
            on_utterance_end=self._on_utterance_end,
            on_ready=self._on_ready,
            on_error=self._on_error,
            warmup=config.warmup,
        )
        self._worker.start()

    # -----------------------------------------------------------------------
    # Helpers
    # -----------------------------------------------------------------------

    def _log(self, text: str, force: bool = False) -> None:
        """Log *text*: a warning if *force* (always shown), else informational."""
        log.log(logging.WARNING if force else logging.INFO, "%s", text)

    def _set_tts_state(self, state: TTSState) -> None:
        """Change state, telling subscribers only when it is a change."""
        if state is not self._state or state is TTSState.LOADING:
            self.set_state(state)

    def _list_interfaces(self) -> list[str]:
        return super()._list_interfaces() + ["tts", "playback", "models"]

    def _models_in_use(self) -> dict[str, models.Entry | None]:
        return {"model": self._entry}

    def _list_models(self) -> list[dict]:
        # The registry entry, plus how the model is called (voices, languages).
        profiles = {p.alias: p.to_dict() for p in list_models()}
        return [
            {**profiles.get(e.alias, {}), **e.to_dict()}
            for e in models.entries("tts", "model")
        ]

    def _get_config(self) -> dict:
        return {
            "model": self.profile.alias,
            "hub_id": self.profile.hub_id,
            "backend": self._backend.name,
            "license": self.profile.license,
            "commercial": self.profile.commercial,
            "voice": self._voice or self.profile.default_voice,
            "lang": self._lang or self.profile.default_lang,
            "speed": self._speed,
            "sample_rate": self._backend.sample_rate,
            "streams": self.profile.streams,
            "device": self.profile.device,
            "isolate": self.config.isolate,
            "play_audio": self.config.play_audio,
            "playback_ring": self._ring.path if self._ring is not None else None,
            "registry": self._registry_config(),
        }

    @property
    def worker(self) -> SynthesisWorker:
        return self._worker

    # -----------------------------------------------------------------------
    # Worker callbacks (owner thread)
    # -----------------------------------------------------------------------

    def _on_ready(self) -> None:
        rate = self.config.sample_rate or self._backend.sample_rate
        try:
            self._player.start(rate)
        except Exception as exc:
            self._log(f"Audio output unavailable ({exc}); speakers off.", force=True)
            self._player = NullPlayer(self._on_speech_start, self._on_speech_end)
            self._player.start(rate)
        self._open_playback_ring(rate)
        self._log(f"Ready: {self.profile.alias} at {rate} Hz.")
        self._load_succeeded()

    def _open_playback_ring(self, rate: int) -> None:
        """Publish what the speakers play, if there are speakers."""
        if not self.config.playback_ring or not isinstance(self._player, SpeakerPlayer):
            return
        try:
            ring = SharedAudioRing.create(
                ring_path(self._tool_name),
                rate,
                seconds=self.config.playback_ring_seconds,
            )
        except (OSError, ValueError) as exc:
            self._log(f"Playback ring unavailable ({exc}).", force=True)
            return
        self._ring = ring
        self._player.tap = ring.write
        self._log(f"Publishing playback to {ring.path}.")

    def _on_error(self, where: str, exc: BaseException) -> None:
        if where == "load":
            self._load_failed(exc)
            return
        message = f"{where} failed: {type(exc).__name__}: {exc}"
        self._log(message, force=True)
        self.broadcast("error", message=message)

    def _on_segment_start(self, seg: Segment) -> None:
        self._set_tts_state(TTSState.SYNTHESIZING)
        self._log(f"synthesising [{seg.utterance_id}]: {seg.request.text!r}")

    def _on_chunk(self, seg: Segment, chunk: AudioChunk) -> None:
        if seg.generation != self._worker.generation:
            return  # cancelled while this chunk was being made
        utt = self._utterances.get(seg.utterance_id)
        if utt is not None and utt.first_audio is None:
            utt.first_audio = time.monotonic()
        if utt is not None:
            if utt._part_segment is not seg:  # the first audio of a new chunk
                utt._part_segment = seg
                index = len(utt.parts)
                text = utt.texts[index] if index < len(utt.texts) else seg.request.text
                utt.parts.append(SpokenPart(text))
            utt.parts[-1].audio_s += len(chunk.pcm) / chunk.sample_rate
        self._player.enqueue(seg.utterance_id, chunk.pcm, chunk.sample_rate)
        if self._pcm_subscribers:
            data = _pcm_to_b64(chunk.pcm)
            for pid in list(self._pcm_subscribers):
                self.reply(
                    pid,
                    "audio",
                    utterance_id=seg.utterance_id,
                    sample_rate=chunk.sample_rate,
                    format="s16le",
                    data=data,
                )

    def _on_segment_done(self, seg: Segment, stats: SegmentStats) -> None:
        utt = self._utterances.get(seg.utterance_id)
        if utt is not None:
            utt.audio_s += stats.audio_s
            utt.synth_s += stats.synth_s
            utt.chunks += stats.chunks
            utt.segments += 1
            if utt._part_segment is seg:
                utt.parts[-1].done = True
        if not self._worker.has_pending():
            self._set_tts_state(TTSState.IDLE)

    def _on_utterance_end(self, utterance_id: str) -> None:
        self._player.end_utterance(utterance_id)
        utt = self._utterances.pop(utterance_id, None)
        if utt is None or utt.segments == 0:
            return
        metrics = {
            "utterance_id": utterance_id,
            "model": self.profile.alias,
            "backend": self._backend.name,
            "ttfa_ms": round((utt.first_audio - utt.started) * 1000, 1)
            if utt.first_audio
            else None,
            "audio_s": round(utt.audio_s, 3),
            "synth_s": round(utt.synth_s, 3),
            "rtfx": round(utt.audio_s / utt.synth_s, 2) if utt.synth_s else None,
            "segments": utt.segments,
            "chunks": utt.chunks,
        }
        self._last_metrics = metrics
        self.broadcast("tts_metrics", **metrics)
        self._set_tts_state(TTSState.IDLE)

    # -----------------------------------------------------------------------
    # Player callbacks (audio thread → helper thread)
    # -----------------------------------------------------------------------

    def _on_speech_start(self, utterance_id: str | None) -> None:
        self._is_speaking = True
        self.broadcast("speech_start", utterance_id=utterance_id)

    def _on_speech_end(
        self, utterance_id: str | None, interrupted: bool, **heard
    ) -> None:
        self._is_speaking = False
        if not interrupted:
            self._parts.pop(utterance_id, None)
        self.broadcast(
            "speech_end", utterance_id=utterance_id, interrupted=interrupted, **heard
        )

    def _heard(self, parts: list[SpokenPart] | None, utterance_id: str | None) -> dict:
        """How much of a cancelled utterance the listener heard.

        ``played_s`` and ``spoken_text`` are ``None`` without speakers: a
        client that plays the PCM itself is the one that knows.
        """
        played = self._player.played_seconds(utterance_id)
        if played is None:
            return {"played_s": None, "spoken_text": None}
        return {
            "played_s": round(played, 3),
            "spoken_text": spoken_text(parts or [], played),
        }

    # -----------------------------------------------------------------------
    # Text path
    # -----------------------------------------------------------------------

    def _new_utterance(self, utterance_id: str | None = None) -> str:
        uid = utterance_id or f"u{next(self._uid_counter)}"
        utt = _Utterance(started=time.monotonic())
        self._utterances[uid] = utt
        # Synthesis runs ahead of playback and forgets the utterance when it
        # is done; what was said is kept until the audio has been played.
        self._parts[uid] = utt.parts
        while len(self._parts) > 8:
            del self._parts[next(iter(self._parts))]
        return uid

    def _expand_numbers(self, lang: str | None) -> bool:
        if self.profile.normalizes_text:
            return False
        return is_english(lang or self.profile.default_lang)

    def _submit(
        self,
        uid: str,
        text: str,
        voice: str | None = None,
        lang: str | None = None,
        speed: float | None = None,
    ) -> None:
        lang = lang if lang is not None else self._lang
        original = text
        if self.config.normalize:
            text = normalize_for_speech(text, expand_numbers=self._expand_numbers(lang))
        if not text.strip():
            return
        utt = self._utterances.get(uid)
        if utt is not None:
            # What the client wrote, not what the model is given to read: a
            # cancelled utterance is reported back in the client's own words.
            utt.texts.append(original)
        self._worker.submit(
            uid,
            SynthesisRequest(
                text=text,
                voice=voice if voice is not None else self._voice,
                lang=lang,
                speed=speed if speed is not None else self._speed,
            ),
        )

    def _feed(self, text: str) -> None:
        with self._lock:
            if self._current_uid is None:
                self._current_uid = self._new_utterance()
            uid = self._current_uid
            for chunk in self._chunker.feed(text):
                self._submit(uid, chunk)
            self._arm_idle_timer()

    def _flush(self) -> None:
        with self._lock:
            self._cancel_idle_timer()
            chunks = self._chunker.flush()
            uid = self._current_uid
            if uid is None:
                if not chunks:
                    return
                uid = self._new_utterance()
            for chunk in chunks:
                self._submit(uid, chunk)
            self._worker.end_utterance(uid)
            self._current_uid = None

    def _arm_idle_timer(self) -> None:
        if self.config.idle_flush_ms <= 0:
            return
        self._cancel_idle_timer()
        self._idle_timer = threading.Timer(
            self.config.idle_flush_ms / 1000.0, self._on_idle
        )
        self._idle_timer.daemon = True
        self._idle_timer.start()

    def _cancel_idle_timer(self) -> None:
        timer = getattr(self, "_idle_timer", None)  # absent if construction failed
        if timer is not None:
            timer.cancel()
            self._idle_timer = None

    def _on_idle(self) -> None:
        with self._lock:
            # Only the first chunk is released on a pause; later text waits
            # for a sentence boundary so prosody is not broken mid-sentence.
            if self._current_uid is None or not self._chunker.at_start:
                return
            pending = self._chunker.take_pending()
            if pending:
                self._submit(self._current_uid, pending)

    # -----------------------------------------------------------------------
    # Command handlers (listener thread)
    # -----------------------------------------------------------------------

    def _reject_if_failed(self, pid: int | None) -> bool:
        err = self.load_error
        if err is not None:
            self.reply(pid, "error", message=f"model failed to load: {err}")
            return True
        return False

    def _handle_text(self, msg: dict, pid: int | None) -> None:
        """Append token(s); synthesis starts as soon as a chunk is ready."""
        if self._reject_if_failed(pid):
            return
        token = msg.get("data", msg.get("text", ""))
        if token:
            self._feed(str(token))

    def _handle_flush(self, msg: dict, pid: int | None) -> None:
        """Synthesise what is buffered and close the utterance."""
        self._flush()

    def _handle_speak(self, msg: dict, pid: int | None) -> None:
        """One-shot utterance, optionally with its own id and voice."""
        text = str(msg.get("data", msg.get("text", "")))
        if not text.strip() or self._reject_if_failed(pid):
            return
        # Checked before anything is queued: these come off the wire.
        uid = msg.get("id")
        if uid is not None and not isinstance(uid, (str, int)):
            self.reply(pid, "error", message="id must be a string")
            return
        speed = msg.get("speed")
        if speed is not None:
            try:
                speed = float(speed)
            except (TypeError, ValueError):
                self.reply(pid, "error", message="speed must be a number")
                return
        with self._lock:
            if self._current_uid is not None:
                self._flush()
            uid = self._new_utterance(None if uid is None else str(uid))
            chunker = TextChunker(
                first_min_words=self.config.first_chunk_min_words,
                max_chars=self.config.max_chunk_chars,
            )
            for chunk in chunker.feed(text) + chunker.flush():
                self._submit(
                    uid,
                    chunk,
                    voice=msg.get("voice"),
                    lang=msg.get("lang"),
                    speed=speed,
                )
            self._worker.end_utterance(uid)
        if pid is not None:
            self.reply(pid, "speaking", utterance_id=uid)

    def _handle_cancel(self, msg: dict, pid: int | None) -> None:
        """Stop speaking now: drop buffered text, queued work and audio."""
        with self._lock:
            self._cancel_idle_timer()
            self._chunker.reset()
            pending_uid = self._current_uid
            self._current_uid = None
            self._utterances.clear()
            parts, self._parts = self._parts, {}
        self._worker.cancel()
        speaking_uid = self._player.clear()
        uid = speaking_uid or pending_uid
        heard = self._heard(parts.get(speaking_uid), speaking_uid)
        if speaking_uid is not None or self._is_speaking:
            self._on_speech_end(uid, True, **heard)
        self._set_tts_state(TTSState.IDLE)
        if pid is not None:
            self.reply(pid, "cancelled", utterance_id=uid, **heard)

    def _handle_set_voice(self, msg: dict, pid: int | None) -> None:
        if "voice" in msg:
            self._voice = msg["voice"] or None
        if "lang" in msg:
            self._lang = msg["lang"] or None
        if "speed" in msg:
            try:
                self._speed = float(msg["speed"])
            except (TypeError, ValueError):
                self.reply(pid, "error", message="speed must be a number")
                return
        self.reply(
            pid,
            "voice",
            voice=self._voice or self.profile.default_voice,
            lang=self._lang or self.profile.default_lang,
            speed=self._speed,
        )

    def _reply_async(self, fut, msg: dict, pid, ok_event: str, build) -> None:
        """Answer *msg* with *ok_event* once *fut*, a call on the worker, is done."""
        tag = self.request_tag(msg)

        def wait():
            try:
                result = fut.result(timeout=600)
            except Exception as exc:
                self.reply(pid, "error", message=f"{type(exc).__name__}: {exc}", **tag)
                return
            self.reply(pid, ok_event, **build(result), **tag)

        threading.Thread(target=wait, daemon=True).start()

    def _handle_list_voices(self, msg: dict, pid: int | None) -> None:
        fut = self._worker.call(lambda b: [v.to_dict() for v in b.voices()])
        self._reply_async(
            fut,
            msg,
            pid,
            "voices",
            lambda voices: {
                "voices": voices,
                "current": self._voice or self.profile.default_voice,
            },
        )

    def _handle_clone_voice(self, msg: dict, pid: int | None) -> None:
        name = msg.get("name")
        ref = msg.get("wav") or msg.get("ref_audio")
        if not name or not ref:
            self.reply(pid, "error", message="clone_voice needs 'name' and 'wav'")
            return
        ref_text = msg.get("text") or msg.get("ref_text")
        fut = self._worker.call(lambda b: b.clone_voice(name, ref, ref_text).to_dict())
        self._reply_async(fut, msg, pid, "voice_cloned", lambda v: {"voice": v})

    def _handle_set_output(self, msg: dict, pid: int | None) -> None:
        if pid is None:
            return
        if "pcm" in msg:
            if msg["pcm"]:
                self._pcm_subscribers.add(pid)
            else:
                self._pcm_subscribers.discard(pid)
        self.reply(
            pid,
            "output",
            pcm=pid in self._pcm_subscribers,
            speakers=isinstance(self._player, SpeakerPlayer),
        )

    def _handle_is_speaking(self, _msg: dict, pid: int | None) -> None:
        self.reply(pid, "is_speaking", speaking=self._is_speaking)

    def _handle_get_metrics(self, _msg: dict, pid: int | None) -> None:
        self.reply(pid, "metrics", metrics=self._last_metrics)

    def _handle_get_playback_ring(self, _msg: dict, pid: int | None) -> None:
        ring = self._ring
        if ring is None:
            self.reply(pid, "playback_ring", path=None)
            return
        self.reply(
            pid,
            "playback_ring",
            path=ring.path,
            sample_rate=ring.sample_rate,
            channels=ring.channels,
            capacity=ring.capacity,
            format="f32le",
        )

    # -----------------------------------------------------------------------
    # Cleanup
    # -----------------------------------------------------------------------

    def unsubscribe(self, pid: int):
        self._pcm_subscribers.discard(pid)
        super().unsubscribe(pid)

    def close(self):
        if getattr(self, "_closed", True):
            return
        self._cancel_idle_timer()
        worker = getattr(self, "_worker", None)  # absent if construction failed
        if worker is not None:
            worker.stop()
        player = getattr(self, "_player", None)
        if player is not None:
            player.close()
            ring = getattr(self, "_ring", None)
            if ring is not None:
                player.tap = None
                ring.close()
                self._ring = None
        super().close()
