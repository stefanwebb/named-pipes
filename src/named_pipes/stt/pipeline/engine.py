"""© 2025–2026, Stefan Webb. Some Rights Reserved.

Except where otherwise noted, this work is licensed under a
Creative Commons Attribution-ShareAlike 4.0 International License
https://creativecommons.org/licenses/by-sa/4.0/deed.en

VoicePipeline — the realtime ASR engine.

Wires an echo canceller, isolator, denoiser, VAD, streaming recognizer and
end-of-turn detector into one frame-synchronous loop. Everything runs on the
caller's thread (see ``base`` for why), and the same code path serves the live
microphone
(:meth:`VoicePipeline.run_microphone`) and files (:meth:`VoicePipeline.run_file`),
so offline A/B runs measure exactly what the live agent does.

Turn state machine (per VAD frame)::

    IDLE ──speech ≥ vad_onset_ms──► SPEAKING ──silence ≥ pause_ms──► PAUSED
      ▲                               ▲   │                             │
      │                               └───┼──────── speech ─────────────┤
      │                                   │                             │
      └──── speech_end ◄── turn model says complete / silence ≥ max_silence_ms
                         ◄── recognizer EOU (turn=asr-eou) ◄─────────────┘

While a turn is open every frame of (isolated) audio goes to the recognizer,
including the pauses, so a mid-turn pause never splits the transcript.
"""

from __future__ import annotations

import collections
import logging
import queue
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
from pydantic import BaseModel, Field, model_validator

from named_pipes import models
from named_pipes.logs import enable_console_logging
from named_pipes.pipes.ring import StreamClock
from named_pipes.stt.pipeline import registry
from named_pipes.stt.pipeline.base import (
    SAMPLE_RATE,
    VAD,
    ASRUpdate,
    Denoiser,
    EchoCanceller,
    Isolator,
    StreamingASR,
    TurnDetector,
    WordTiming,
    as_mono_f32,
    ms_to_samples,
    tokens_to_words,
)

log = logging.getLogger(__name__)


#: The config fields that name a component, in pipeline order.
COMPONENT_FIELDS = ("aec", "isolator", "denoiser", "vad", "asr", "turn")


class PipelineConfig(BaseModel):
    """Component choice and endpointing parameters.

    ``*_options`` dicts are passed through to the component constructor.
    """

    asr: str = "voxtral"
    asr_model: str | None = None
    asr_options: dict = Field(default_factory=dict)

    vad: str = "silero"
    vad_model: str | None = None
    vad_options: dict = Field(default_factory=dict)

    turn: str = "silence"
    turn_model: str | None = None
    turn_options: dict = Field(default_factory=dict)

    denoiser: str | None = None
    denoiser_model: str | None = None
    denoiser_options: dict = Field(default_factory=dict)
    #: Also feed denoised audio to the recognizer (usually hurts modern ASR).
    denoise_asr: bool = False

    isolator: str | None = None
    isolator_model: str | None = None
    isolator_options: dict = Field(default_factory=dict)

    #: Echo canceller: removes what the loudspeaker plays (the agent's voice)
    #: from the microphone, so the agent does not hear itself and the user
    #: can talk over it without headphones. ``"kalman"`` reads the far end
    #: from the TTS server's playback ring; ``aec_options={"reference": NAME}``
    #: names another TTS server or a ring path.
    aec: str | None = None
    aec_model: str | None = None
    aec_options: dict = Field(default_factory=dict)

    vad_threshold: float = 0.5
    #: Continuous speech needed to open a turn.
    vad_onset_ms: int = 64
    #: Silence after which the turn detector is consulted.
    pause_ms: int = 200
    #: Silence that always closes the turn. ``None``: 1000 ms for
    #: ``turn="silence"``, else 2500 ms (the turn model normally fires first).
    max_silence_ms: int | None = None
    #: Turn-complete probability needed to close the turn at a pause.
    turn_threshold: float = 0.5
    #: Audio kept from before the onset and prepended to the utterance.
    pre_roll_ms: int = 320
    #: Safety cap on one turn's length (0 disables).
    max_turn_s: float = 120.0

    #: Let a component load a model the model registry does not list for it
    #: (``asr_model="local/checkpoint"``). The components themselves are
    #: always ones the registry lists.
    allow_unvetted: bool = False

    @model_validator(mode="after")
    def _listed_models(self) -> PipelineConfig:
        for kind in COMPONENT_FIELDS:
            name = getattr(self, kind)
            if name and name != "none":
                registry.check_model(
                    kind,  # type: ignore[arg-type]
                    name,
                    getattr(self, f"{kind}_model"),
                    self.allow_unvetted,
                )
        return self

    def registry_entries(self) -> dict[str, models.Entry | None]:
        """The model registry's entry for each component this config loads.

        ``None`` for a component the registry does not list (one registered
        in code) and for a model it does not list for the component.
        """
        return {
            kind: registry.entry(kind, name, getattr(self, f"{kind}_model"))  # type: ignore[arg-type]
            for kind in COMPONENT_FIELDS
            if (name := getattr(self, kind)) and name != "none"
        }

    def resolved_max_silence_ms(self) -> int:
        if self.max_silence_ms is not None:
            return self.max_silence_ms
        return 1000 if self.turn == "silence" else 2500


class PipelineListener:
    """Receives pipeline events. Override what you need; all are no-ops.

    Called synchronously from the pipeline thread — keep handlers quick.
    """

    def on_ready(self) -> None: ...

    def on_speech_start(self, abs_start: float) -> None: ...

    def on_audio(self, chunk: np.ndarray) -> None:
        """Recognizer-path audio of the open turn (pre-roll included)."""

    def on_token(self, delta: str) -> None: ...

    def on_text(self, text: str, revised: bool) -> None:
        """Full running transcript after each change; ``revised`` when it is
        not an extension of the previous text."""

    def on_words(self, words: list[WordTiming], abs_start: float) -> None:
        """Recognizer word timings for the open turn changed (recognizers with
        ``emits_timings``). ``words`` are seconds relative to ``abs_start``,
        the turn's start (pre-roll included) in Unix time."""

    def on_pause(self, info: dict) -> None:
        """Silence reached ``pause_ms`` but the turn was judged incomplete."""

    def on_resume(self) -> None: ...

    def on_speech_end(self, info: dict) -> None: ...


@dataclass
class TurnStats:
    """Per-turn measurements, in audio time unless noted."""

    start_sample: int = 0
    last_voice_sample: int = 0
    first_token_sample: int | None = None
    pauses: int = 0
    asr_wall_s: float = 0.0
    turn_wall_s: float = 0.0


@dataclass
class RunStats:
    """Cumulative wall-clock compute per stage over a session."""

    audio_s: float = 0.0
    aec_s: float = 0.0
    isolator_s: float = 0.0
    denoiser_s: float = 0.0
    vad_s: float = 0.0
    asr_s: float = 0.0
    turn_s: float = 0.0
    turns: list[dict] = field(default_factory=list)

    def to_dict(self) -> dict:
        busy = (
            self.aec_s
            + self.isolator_s
            + self.denoiser_s
            + self.vad_s
            + self.asr_s
            + self.turn_s
        )
        return {
            "audio_s": round(self.audio_s, 3),
            "compute_s": round(busy, 3),
            "rtf": round(busy / self.audio_s, 4) if self.audio_s else None,
            "per_stage_s": {
                "aec": round(self.aec_s, 3),
                "isolator": round(self.isolator_s, 3),
                "denoiser": round(self.denoiser_s, 3),
                "vad": round(self.vad_s, 3),
                "asr": round(self.asr_s, 3),
                "turn": round(self.turn_s, 3),
            },
            "turns": self.turns,
        }


class _State:
    IDLE = "idle"
    SPEAKING = "speaking"
    PAUSED = "paused"


class VoicePipeline:
    """Realtime ASR engine. Not thread-safe: drive it from one thread."""

    def __init__(
        self,
        config: PipelineConfig | None = None,
        listener: PipelineListener | None = None,
        *,
        components: dict | None = None,
        verbose: bool = False,
    ):
        self.config = config or PipelineConfig()
        self.listener = listener or PipelineListener()
        self.verbose = verbose
        if verbose:
            enable_console_logging(verbose=True)
        # Pre-built components (tests, custom code) win over the registry.
        self._injected = dict(components or {})
        self.asr: StreamingASR | None = None
        self.vad: VAD | None = None
        self.turn: TurnDetector | None = None
        self.denoiser: Denoiser | None = None
        self.isolator: Isolator | None = None
        self.aec: EchoCanceller | None = None
        self._loaded = False
        self._running = False
        self._calls: queue.SimpleQueue = queue.SimpleQueue()
        self.stats = RunStats()
        self._reset_stream_state()

    def call_soon(self, fn: Callable[[], None]) -> None:
        """Run ``fn`` on the pipeline thread before the next chunk.

        Use this from other threads to touch components (e.g. an isolator's
        ``reset_speaker``) without racing the audio loop. Runs immediately if no
        live session is active.
        """
        if self._running:
            self._calls.put(fn)
        else:
            fn()

    def _run_calls(self) -> None:
        while True:
            try:
                fn = self._calls.get_nowait()
            except queue.Empty:
                return
            try:
                fn()
            except Exception as e:  # never kill the audio loop
                self._log(f"call_soon callback failed: {e}")

    # ------------------------------------------------------------------
    # Construction
    # ------------------------------------------------------------------

    def _build(self, kind: str, name: str | None, model, options):
        if kind in self._injected:
            return self._injected[kind]
        if not name or name == "none":
            return None
        return registry.build(kind, name, model, **options)

    def load(self) -> None:
        """Build and load every component. Idempotent."""
        if self._loaded:
            return
        c = self.config
        t0 = time.perf_counter()
        self.aec = self._build("aec", c.aec, c.aec_model, c.aec_options)
        self.isolator = self._build(
            "isolator", c.isolator, c.isolator_model, c.isolator_options
        )
        self.denoiser = self._build(
            "denoiser", c.denoiser, c.denoiser_model, c.denoiser_options
        )
        self.vad = self._build("vad", c.vad, c.vad_model, c.vad_options)
        self.turn = self._build("turn", c.turn, c.turn_model, c.turn_options)
        self.asr = self._build("asr", c.asr, c.asr_model, c.asr_options)
        if self.vad is None or self.asr is None or self.turn is None:
            raise ValueError(
                "pipeline needs at least an asr, a vad and a turn detector"
            )
        for comp in (
            self.aec,
            self.isolator,
            self.denoiser,
            self.vad,
            self.turn,
            self.asr,
        ):
            if comp is None:
                continue
            ts = time.perf_counter()
            self._log(f"loading {type(comp).__name__} ({comp.model or comp.name})…")
            comp.load()
            self._log(f"  ready in {time.perf_counter() - ts:.1f}s")
        self.turn.bind(vad=self.vad, asr=self.asr)
        self._loaded = True
        self._log(f"pipeline loaded in {time.perf_counter() - t0:.1f}s")
        self._reset_stream_state()

    @property
    def loaded(self) -> bool:
        """True once :meth:`load` has built every component."""
        return self._loaded

    def describe(self) -> dict:
        def d(comp):
            return comp.describe() if comp is not None else None

        return {
            "asr": d(self.asr),
            "vad": d(self.vad),
            "turn": d(self.turn),
            "denoiser": d(self.denoiser),
            "isolator": d(self.isolator),
            "aec": d(self.aec),
            "denoise_asr": self.config.denoise_asr,
            "endpointing": {
                "vad_threshold": self.config.vad_threshold,
                "vad_onset_ms": self.config.vad_onset_ms,
                "pause_ms": self.config.pause_ms,
                "max_silence_ms": self.config.resolved_max_silence_ms(),
                "turn_threshold": self.config.turn_threshold,
                "pre_roll_ms": self.config.pre_roll_ms,
            },
        }

    def close(self) -> None:
        for comp in (
            self.asr,
            self.turn,
            self.vad,
            self.denoiser,
            self.isolator,
            self.aec,
        ):
            if comp is not None:
                try:
                    comp.close()
                except Exception:
                    pass

    # ------------------------------------------------------------------
    # Stream state
    # ------------------------------------------------------------------

    def _reset_stream_state(self) -> None:
        self._state = _State.IDLE
        self._pos = 0  # samples consumed by the VAD so far
        self._wall0: float | None = None
        self._vad_buf = np.zeros(0, dtype=np.float32)
        self._asr_buf = np.zeros(0, dtype=np.float32)
        self._onset = 0
        self._silence = 0
        self._queried = False
        self._text = ""
        self._timings = []
        self._words = []
        self._asr_pending: list[np.ndarray] = []
        self._end_request: tuple[str, float | None] | None = None
        self._turn_frames: collections.deque = collections.deque()
        self._turn_frames_len = 0
        self._ts = TurnStats()
        self._last_prob: float | None = None
        delay = 0.0
        for e in (
            getattr(self, "aec", None),
            getattr(self, "isolator", None),
            getattr(self, "denoiser", None),
        ):
            if e is not None:
                delay += e.delay_ms
        # Pre-roll is measured from speech onset, so it also covers the onset
        # detection lag and any enhancer delay.
        self._pre_roll_max = ms_to_samples(
            self.config.pre_roll_ms + self.config.vad_onset_ms + delay
        )
        self._pre_roll: collections.deque = collections.deque()
        self._pre_roll_vad: collections.deque = collections.deque()
        self._pre_roll_len = 0

    def reset(self) -> None:
        """Forget the current stream (keeps loaded models and speaker enrollment)."""
        for comp in (self.asr, self.vad, self.turn):
            if comp is not None:
                comp.reset()
        for enh in (self.denoiser, self.aec):
            if enh is not None:
                enh.reset()
        self._reset_stream_state()

    @property
    def in_turn(self) -> bool:
        return self._state != _State.IDLE

    @property
    def text(self) -> str:
        return self._text

    def _abs(self, sample: int) -> float:
        return (self._wall0 or 0.0) + sample / SAMPLE_RATE

    def _log(self, msg: str) -> None:
        if self.verbose:
            log.info("%s", msg)

    # ------------------------------------------------------------------
    # Audio in
    # ------------------------------------------------------------------

    def feed(
        self,
        audio,
        wall0: float | None = None,
        *,
        capture_time: float | None = None,
    ) -> None:
        """Process a chunk of 16 kHz mono audio (any length).

        ``wall0`` anchors sample 0 to a Unix time so ``abs_start`` in events is
        absolute; only the first non-None value is used. ``capture_time`` is
        the Unix time this chunk's first sample was captured; the echo
        canceller uses it to line the microphone up with the loudspeaker.
        """
        if not self._loaded:
            self.load()
        self._run_calls()
        if self._wall0 is None and wall0 is not None:
            self._wall0 = wall0
        raw = as_mono_f32(audio)
        if raw.size == 0:
            return
        self.stats.audio_s += raw.size / SAMPLE_RATE

        if self.aec is not None:
            t = time.perf_counter()
            raw = self.aec.process(raw, capture_time)
            self.stats.aec_s += time.perf_counter() - t
        asr_path = raw
        if self.isolator is not None:
            t = time.perf_counter()
            asr_path = self.isolator.process(raw)
            self.stats.isolator_s += time.perf_counter() - t
        vad_path = asr_path
        if self.denoiser is not None:
            t = time.perf_counter()
            vad_path = self.denoiser.process(asr_path)
            self.stats.denoiser_s += time.perf_counter() - t
            if self.config.denoise_asr:
                asr_path = vad_path

        self._vad_buf = np.concatenate([self._vad_buf, vad_path])
        self._asr_buf = np.concatenate([self._asr_buf, asr_path])
        f = self.vad.frame_samples
        n_frames = len(self._vad_buf) // f
        for i in range(n_frames):
            vf = self._vad_buf[i * f : (i + 1) * f]
            af = self._asr_buf[i * f : (i + 1) * f]
            self._step_frame(vf, af)
        if n_frames:
            self._vad_buf = self._vad_buf[n_frames * f :]
            self._asr_buf = self._asr_buf[n_frames * f :]
        if self.in_turn:
            self._drain_asr()
            self._maybe_end_requested()

    def finish(self) -> None:
        """End of stream: close any open turn."""
        if self.in_turn:
            if len(self._asr_buf):
                self._asr_pending.append(self._asr_buf.copy())
                self.listener.on_audio(self._asr_buf.copy())
            self._end_turn("stream_end", None)
        self._vad_buf = np.zeros(0, dtype=np.float32)
        self._asr_buf = np.zeros(0, dtype=np.float32)

    # ------------------------------------------------------------------
    # Per-frame state machine
    # ------------------------------------------------------------------

    def _step_frame(self, vf: np.ndarray, af: np.ndarray) -> None:
        c = self.config
        f = len(vf)
        t = time.perf_counter()
        prob = float(self.vad(vf))
        self.stats.vad_s += time.perf_counter() - t
        self._last_prob = prob
        self._pos += f
        speech = prob >= c.vad_threshold

        if self._state == _State.IDLE:
            self._push_pre_roll(af, vf)
            self._onset = self._onset + f if speech else 0
            if self._onset >= max(f, ms_to_samples(c.vad_onset_ms)):
                self._start_turn()
            return

        # In a turn: everything goes to the recognizer and the turn detector.
        self._asr_pending.append(af)
        self.listener.on_audio(af)
        self._push_turn_audio(vf)
        t = time.perf_counter()
        self.turn.observe(vf)
        dt = time.perf_counter() - t
        self._ts.turn_wall_s += dt
        self.stats.turn_s += dt

        if speech:
            self._silence = 0
            self._ts.last_voice_sample = self._pos
            if self._state == _State.PAUSED:
                self._state = _State.SPEAKING
                self._queried = False
                self.listener.on_resume()
        else:
            self._silence += f
            if self._silence >= ms_to_samples(c.pause_ms):
                if self._state == _State.SPEAKING:
                    self._state = _State.PAUSED
                    self._queried = False
                if not self._queried or self.turn.poll_during_pause:
                    first = not self._queried
                    self._queried = True
                    # Bring the transcript up to date for text-aware detectors.
                    self._drain_asr()
                    t = time.perf_counter()
                    p = self.turn.predict(self._turn_window(), self._text)
                    dt = time.perf_counter() - t
                    self._ts.turn_wall_s += dt
                    self.stats.turn_s += dt
                    if p is not None and p >= c.turn_threshold:
                        self._end_turn("turn_model", p)
                        return
                    if first:
                        self._ts.pauses += 1
                        self.listener.on_pause(
                            {
                                "turn_prob": None if p is None else round(p, 4),
                                "silence_ms": round(1000 * self._silence / SAMPLE_RATE),
                            }
                        )
            if self._silence >= ms_to_samples(c.resolved_max_silence_ms()):
                self._end_turn("silence", None)
                return

        self._maybe_end_requested()
        if (
            self.in_turn
            and c.max_turn_s
            and self._pos - self._ts.start_sample >= c.max_turn_s * SAMPLE_RATE
        ):
            self._end_turn("max_length", None)

    def _push_pre_roll(self, af: np.ndarray, vf: np.ndarray) -> None:
        self._pre_roll.append(af)
        self._pre_roll_vad.append(vf)
        self._pre_roll_len += len(af)
        while self._pre_roll and self._pre_roll_len - len(self._pre_roll[0]) >= max(
            self._pre_roll_max, 1
        ):
            self._pre_roll_len -= len(self._pre_roll.popleft())
            self._pre_roll_vad.popleft()

    def _push_turn_audio(self, vf: np.ndarray) -> None:
        self._turn_frames.append(vf)
        self._turn_frames_len += len(vf)
        cap = int(self.turn.window_s * SAMPLE_RATE)
        while (
            self._turn_frames
            and self._turn_frames_len - len(self._turn_frames[0]) >= cap
        ):
            self._turn_frames_len -= len(self._turn_frames.popleft())

    def _turn_window(self) -> np.ndarray:
        if not self._turn_frames:
            return np.zeros(0, dtype=np.float32)
        return np.concatenate(list(self._turn_frames))

    def _start_turn(self) -> None:
        self._state = _State.SPEAKING
        self._onset = 0
        self._silence = 0
        self._queried = False
        self._text = ""
        self._timings = []
        self._words = []
        self._end_request = None
        start = self._pos - self._pre_roll_len
        self._ts = TurnStats(start_sample=start, last_voice_sample=self._pos)
        self.asr.reset()
        self.turn.reset()
        self._turn_frames.clear()
        self._turn_frames_len = 0
        pre = list(self._pre_roll)
        pre_vad = list(self._pre_roll_vad)
        self._pre_roll.clear()
        self._pre_roll_vad.clear()
        self._pre_roll_len = 0
        self.listener.on_speech_start(self._abs(start))
        if pre:
            a = np.concatenate(pre)
            self._asr_pending.append(a)
            self.listener.on_audio(a)
            for v in pre_vad:
                self._push_turn_audio(v)
                self.turn.observe(v)

    def _drain_asr(self) -> None:
        if not self._asr_pending:
            return
        audio = (
            self._asr_pending[0]
            if len(self._asr_pending) == 1
            else np.concatenate(self._asr_pending)
        )
        self._asr_pending = []
        t = time.perf_counter()
        updates = self.asr.accept(audio)
        dt = time.perf_counter() - t
        self._ts.asr_wall_s += dt
        self.stats.asr_s += dt
        self._apply(updates)

    def _apply(self, updates: list[ASRUpdate]) -> None:
        for u in updates or ():
            before = self._text
            if u.timings is not None:
                if u.text is not None:
                    self._timings = list(u.timings)
                else:
                    self._timings.extend(u.timings)
            if u.text is not None:
                new = u.text
                if new != before:
                    if new.startswith(before):
                        self._emit_token(new[len(before) :])
                        self._text = new
                        self.listener.on_text(new, False)
                    else:
                        self._text = new
                        self.listener.on_text(new, True)
            elif u.delta:
                self._text = before + u.delta
                self._emit_token(u.delta)
                self.listener.on_text(self._text, False)
            if u.timings is not None:
                self._emit_words()
            if (
                self.turn is not None
                and self.turn.on_asr_update(u, self._text)
                and self._end_request is None
            ):
                self._end_request = ("asr_eou", 1.0)

    def _emit_words(self) -> None:
        words = tokens_to_words(self._timings)
        if words != self._words:
            self._words = words
            self.listener.on_words(words, self._abs(self._ts.start_sample))

    def _emit_token(self, delta: str) -> None:
        if not delta:
            return
        if self._ts.first_token_sample is None:
            self._ts.first_token_sample = self._pos
        self.listener.on_token(delta)

    def _maybe_end_requested(self) -> None:
        if self._end_request is not None and self.in_turn:
            reason, p = self._end_request
            self._end_turn(reason, p)

    def _end_turn(self, reason: str, prob: float | None) -> None:
        self._drain_asr()
        t = time.perf_counter()
        self._apply(self.asr.flush())
        flush_s = time.perf_counter() - t
        self._ts.asr_wall_s += flush_s
        self.stats.asr_s += flush_s
        ts = self._ts
        info = {
            "reason": reason,
            "turn_prob": None if prob is None else round(float(prob), 4),
            "text": self._text,
            "abs_start": round(self._abs(ts.start_sample), 3),
            "abs_end": round(self._abs(self._pos), 3),
            "speech_ms": round(
                1000 * (ts.last_voice_sample - ts.start_sample) / SAMPLE_RATE
            ),
            # Silence between the last voiced frame and the decision: the
            # endpointing delay the user feels, before compute.
            "endpoint_ms": round(
                1000 * (self._pos - ts.last_voice_sample) / SAMPLE_RATE
            ),
            "first_token_ms": None
            if ts.first_token_sample is None
            else round(1000 * (ts.first_token_sample - ts.start_sample) / SAMPLE_RATE),
            "flush_ms": round(1000 * flush_s, 1),
            "asr_compute_ms": round(1000 * ts.asr_wall_s, 1),
            "turn_compute_ms": round(1000 * ts.turn_wall_s, 1),
            "pauses": ts.pauses,
        }
        if self._words:
            t0 = self._abs(ts.start_sample)
            info["asr_words"] = [
                {
                    "word": w.word,
                    "start": round(t0 + w.start, 3),
                    "end": round(t0 + w.end, 3),
                }
                for w in self._words
            ]
        self.stats.turns.append(info)
        self._state = _State.IDLE
        self._onset = 0
        self._silence = 0
        self._queried = False
        self._end_request = None
        self._asr_pending = []
        self._turn_frames.clear()
        self._turn_frames_len = 0
        self.asr.reset()
        self.turn.reset()
        self.vad.reset()
        self.listener.on_speech_end(info)

    # ------------------------------------------------------------------
    # Drivers
    # ------------------------------------------------------------------

    def run_file(
        self,
        path_or_audio,
        sample_rate: int | None = None,
        chunk_ms: int = 80,
        realtime: bool = False,
        trailing_silence_ms: int = 0,
    ) -> dict:
        """Stream a file (or array) through the pipeline in ``chunk_ms`` chunks.

        Returns :meth:`RunStats.to_dict`. With ``realtime=True`` chunks are paced
        at wall-clock speed, as the microphone would deliver them.
        """
        from named_pipes.stt.pipeline.audio_io import load_audio

        audio = load_audio(path_or_audio, sample_rate)
        if trailing_silence_ms:
            audio = np.concatenate(
                [audio, np.zeros(ms_to_samples(trailing_silence_ms), np.float32)]
            )
        self.load()
        self.reset()
        self.stats = RunStats()
        step = ms_to_samples(chunk_ms)
        t_start = time.perf_counter()
        for i in range(0, len(audio), step):
            self.feed(audio[i : i + step], wall0=0.0)
            if realtime:
                target = t_start + (i + step) / SAMPLE_RATE
                delay = target - time.perf_counter()
                if delay > 0:
                    time.sleep(delay)
        self.finish()
        return self.stats.to_dict()

    def run_microphone(
        self,
        stop_event: threading.Event,
        device: int | None = None,
        block_ms: int = 80,
        on_ready: Callable[[], None] | None = None,
    ) -> None:
        """Capture from the microphone until ``stop_event`` is set."""
        import sounddevice as sd

        self.load()
        self.reset()
        lock = threading.Lock()
        chunks: list[np.ndarray] = []
        anchor = {"wall0": None, "captured": 0, "pending_time": None}
        clock = StreamClock()

        def callback(indata, frames, time_info, status):
            now = time.time()
            try:
                adc = float(time_info.inputBufferAdcTime)
                current = float(time_info.currentTime)
            except Exception:
                adc = current = 0.0
            # When this block's first sample was captured. The stream clock
            # absorbs callbacks that run late while the recognizer is busy.
            if adc > 0.0 and current > 0.0:
                captured_at = clock.unix(adc, current, now)
            else:  # no times from the host API: the block has just ended
                captured_at = now - frames / SAMPLE_RATE
            with lock:
                if anchor["wall0"] is None:
                    anchor["wall0"] = now - (current - adc)
                if not chunks:
                    anchor["pending_time"] = captured_at
                chunks.append(indata[:, 0].copy())
                anchor["captured"] += frames

        stream = sd.InputStream(
            samplerate=SAMPLE_RATE,
            channels=1,
            dtype="float32",
            blocksize=ms_to_samples(block_ms),
            device=device,
            callback=callback,
        )
        stream.start()
        self._running = True
        try:
            if on_ready is not None:
                on_ready()
            self.listener.on_ready()
            while not stop_event.is_set():
                with lock:
                    pending = chunks[:]
                    chunks.clear()
                    wall0 = anchor["wall0"]
                    captured_at = anchor["pending_time"]
                if not pending:
                    self._run_calls()
                    time.sleep(0.01)
                    continue
                self.feed(
                    np.concatenate(pending), wall0=wall0, capture_time=captured_at
                )
        finally:
            self._running = False
            stream.stop()
            stream.close()
            with lock:
                pending = chunks[:]
                chunks.clear()
            if pending:
                self.feed(np.concatenate(pending))
            self.finish()
