"""© 2025–2026, Stefan Webb. Some Rights Reserved.

Except where otherwise noted, this work is licensed under a
Creative Commons Attribution-ShareAlike 4.0 International License
https://creativecommons.org/licenses/by-sa/4.0/deed.en

Generic ``StreamingASR`` adapter over mlx-audio's live-input session contract.

mlx-audio (MIT, https://github.com/Blaizzy/mlx-audio) defines one
model-independent streaming protocol, ``mlx_audio.stt.streaming.StreamingSession``:
``feed(pcm)`` queues native-rate audio without inference, ``step()`` runs one
bounded unit of MLX work and returns append-only text deltas, ``close()`` marks
end of input, and ``done`` turns true once the tail has been decoded. This
module drives any model whose ``create_streaming_session(**options)`` returns
such a session. Registry entries using it:

* ``nemotron-en`` — ``nvidia/nemotron-speech-streaming-en-0.6b`` (NVIDIA Open
  Model License). mlx-audio loads NVIDIA's native Transformers checkpoint
  directly (``model.safetensors``, ~2.5 GB fp32; the ``.nemo``/GGUF files in the
  repo are not downloaded). Cache-aware FastConformer-RNNT; English;
  ``transcription_delay_ms`` in {80, 160, 560, 1120} = (lookahead + 1) x 80 ms.
  The weights stay fp32 (~2.5 GB of Metal memory): casting them to bfloat16
  after loading made streaming slower and then stalled the GPU in testing.
* ``nemotron-3.5`` — ``mlx-community/nemotron-3.5-asr-streaming-0.6b-8bit``
  (OpenMDW-1.1). Same architecture with a language-ID prompt; 40 locales;
  ``language="en-US"`` / ``"auto"`` (the default ``auto`` may emit a leading
  ``<xx-XX>`` tag, which mlx-audio's tokenizer already strips); delays
  {80, 320, 560, 1120}.
* ``nemotron-unified`` — ``mlx-community/nemotron-labs-unified-asr-0.6b-8bit``
  (NVIDIA Open Model License). Non-causal encoder streamed *buffered*: every
  step re-encodes left context + chunk + right context. Any delay from 160 to
  2080 ms (rounded to 80 ms frames); ``language`` is a bare code (``"en"``).
* ``voxtral-mlx-audio`` — ``mlx-community/Voxtral-Mini-4B-Realtime-2602-4bit``
  (Apache-2.0). Causal audio encoder + 3.4B LM decoder running
  ``transcription_delay_ms`` (default 480) behind the audio. Emits EOS when it
  thinks the speaker has finished; that is surfaced as ``ASRUpdate(eou=True)``
  and a fresh session picks up any further audio.

Driving the session. The engine calls ``accept`` with 32-160 ms chunks (or
more after a stall). Each ``accept`` feeds the audio and then steps until the
session has consumed everything it *can* consume right now. The protocol warns
that an empty delta list does not imply completion (an RNNT step may evaluate
only blanks, a Voxtral step may only encode audio), so the stopping rule
inspects the session's work queues where the implementation is known:

* Nemotron (``NemotronStreamingSession``): stop when both the raw-audio queue
  (``_audio``) and the encoded-but-undecoded frame queue (``_encoded``) are
  empty. Leftover audio shorter than an encoder chunk is moved into the
  frontend's own buffer on ingest, so this always terminates.
* Voxtral (``VoxtralStreamingSession``): every step ingests the whole queue;
  stop once the decoder has caught up with the encoded audio
  (``_n_adapter() <= _pos``) or is still waiting for its prefill window.
* Anything else: stop after ``patience`` consecutive steps with no text.

Every loop also has a hard step cap so a misbehaving session cannot spin
forever; leftover work is picked up by the next ``accept``.

Sessions are reused across utterances where the implementation has a
``reset()`` (Nemotron documents it as safe on the decoder thread, with no step
in flight; it rebuilds the same state as the constructor). Otherwise
(Voxtral) a new session is created. Either happens inside ``reset()``, which
the engine calls right after the previous turn ends, so session construction
stays off the latency-critical path of the next turn.

Token timings (``emits_timings``, Nemotron sessions only). The session API
returns bare text deltas, so the adapter wraps the session's model in a thin
proxy (:class:`_JointTap`) that records, for every RNN-T joint evaluation, the
global encoder-frame index being decoded (chunks popped so far + the
session's ``_frame``). After each ``step`` the recorded joint outputs are
argmax-ed in one batched call and replayed through the session's own
emission rule (non-blank, ``tokenizer.decode``, first piece left-stripped);
when the replayed pieces equal the step's deltas, each token gets the span
``[frame, frame + 1) x 80 ms`` (encoder frame = subsampling x hop). If they
ever disagree (an mlx-audio change), the step's tokens fall back to the last
recorded frame. Times then follow the text through the adapter's cleaning
(tag stripping, whitespace collapsing) via
:class:`~named_pipes.stt.asr._timing.CharTimeline`, so the timing texts always
concatenate to the emitted text. ``timing_offset_ms`` (signed, default: the
per-model calibration below) is added to every time. Voxtral sessions and
unknown session types emit no timings.

Calibration: ``VoicePipeline(asr=<name>, vad="energy", turn="silence")`` over
4 clips of single words synthesised with macOS ``say`` (trimmed, joined with
80-250 ms gaps and one 600 ms pause; 35 words), registry-default delays.
Raw frame times were early/late by the mean signed start error below, which
the default offset removes (residuals after calibration in parentheses;
``say`` concatenations are out of domain, so treat them as indicative):

=================  ========  ======  ==========================================
registry name      delay     raw     default (start MAE / end MAE, %<=50/100 ms)
=================  ========  ======  ==========================================
nemotron-en        160 ms    +520    -520 ms (120 / 285 ms, 26% / 44%)
nemotron-3.5       560 ms    +456    -460 ms (113 / 283 ms, 29% / 56%)
nemotron-unified   560 ms    +320    -320 ms (58 / 290 ms, 55% / 91%)
parakeet-eou       160 ms    +373    -370 ms (148 / 271 ms, 20% / 40%)
=================  ========  ======  ==========================================

(raw = mean signed start error in ms without an offset.) RNN-T emits a
token after hearing it, so the bias is large and positive; ends come out
early by roughly the word length minus 80 ms. Other delays shift the bias;
recalibrate when changing ``transcription_delay_ms``. Models not in
``DEFAULT_TIMING_OFFSETS_MS`` get ``FALLBACK_TIMING_OFFSET_MS``.

Caveats: everything runs on the caller's thread (mlx-audio allows ``feed`` on
another thread, but this pipeline keeps all Metal work on one). Nemotron
sessions refuse more than 30 s of queued input, so very large ``accept`` calls
are fed in slices with decoding in between.
"""

from __future__ import annotations

import inspect
import re

import numpy as np

from named_pipes import models
from named_pipes.stt.asr._timing import CharTimeline, shift
from named_pipes.stt.pipeline.base import (
    SAMPLE_RATE,
    ASRUpdate,
    StreamingASR,
    StreamResampler,
)

# Leading language tags some multilingual decoders print ("<en-US>", "[en]").
_TAG_RE = re.compile(
    r"^\s*(?:<[A-Za-z]{2,3}(?:[-_][A-Za-z]{2,4})?>|\[[A-Za-z]{2,3}\])\s*"
)
_WS_RE = re.compile(r"\s+")
_MAX_FEED_S = 8.0  # slice size for very large accepts (Nemotron caps its queue at 30 s)

#: Calibrated ``timing_offset_ms`` per model (see the module docstring).
DEFAULT_TIMING_OFFSETS_MS: dict[str, float] = {
    "nvidia/nemotron-speech-streaming-en-0.6b": -520.0,
    "mlx-community/nemotron-3.5-asr-streaming-0.6b-8bit": -460.0,
    "mlx-community/nemotron-labs-unified-asr-0.6b-8bit": -320.0,
}
#: Fallback for models without a calibration.
FALLBACK_TIMING_OFFSET_MS = -400.0


def _n_nonspace(text: str) -> int:
    return sum(1 for ch in text if not ch.isspace())


class _JointTap:
    """Proxy for a ``NemotronStreamingSession``'s model that records the global
    encoder frame (and output) of every RNN-T joint evaluation.

    Everything except ``joint`` is forwarded to the wrapped model, so the
    session (and its buffered encoder state) behave exactly as before.
    """

    def __init__(self, model, session):
        self._model = model
        self._session = session
        self.reset()

    def reset(self) -> None:
        self.frames: list[int] = []
        self.outs: list = []
        self._head = None  # chunk currently being decoded (identity)
        self._base = 0  # frames in the chunks before it

    def clear(self) -> None:
        self.frames = []
        self.outs = []

    def __getattr__(self, name):
        if name.startswith("__") or name in ("_model", "_session"):
            raise AttributeError(name)
        return getattr(self._model, name)

    def joint(self, feature, output):
        out = self._model.joint(feature, output)
        s = self._session
        head = s._encoded[0]
        if head is not self._head:
            if self._head is not None:
                self._base += int(self._head.shape[1])
            self._head = head
        self.frames.append(self._base + int(s._frame))
        self.outs.append(out)
        return out

    def replay(self, has_text: bool) -> list[tuple[str, int]]:
        """``(piece, frame)`` for the evaluations since :meth:`clear` that
        emitted text, by the session's own rule."""
        if not self.outs:
            return []
        import mlx.core as mx
        from mlx_audio.stt.models.nemotron_asr import tokenizer

        flat = mx.concatenate([o.reshape(1, -1) for o in self.outs], axis=0)
        preds = mx.argmax(flat, axis=-1).tolist()
        blank, vocab = self._model.blank_id, self._model.vocabulary
        out = []
        for frame, pred in zip(self.frames, preds):
            if pred == blank:
                continue
            text = tokenizer.decode([pred], vocab)
            if not has_text:
                text = text.lstrip()
            if text:
                has_text = True
                out.append((text, frame))
        return out


class MLXAudioStreamingASR(StreamingASR):
    """Any mlx-audio model exposing ``create_streaming_session``.

    Options:
        transcription_delay_ms: latency/accuracy knob passed to the session
            (see the module docstring for valid values per model).
        language: language key for multilingual models (Nemotron 3.5 /
            Unified); ignored by models whose factory has no ``language``.
        max_decode_tokens: decode budget per ``step`` (RNNT joint evaluations
            or LM tokens). Larger means fewer Python round trips.
        max_steps: hard cap on ``step`` calls per ``accept``/``flush``.
        patience: empty steps tolerated by the generic stopping rule.
        timing_offset_ms: signed correction added to token times (default:
            the model's calibrated value, see the module docstring).
        Any other option is forwarded to ``create_streaming_session`` if the
        factory accepts it (e.g. ``att_context_size`` for Unified,
        ``max_tokens`` for Voxtral), otherwise ignored.
    """

    #: Passed to ``mlx_audio.stt.load``; subclasses with self-converted weights
    #: set it so a missing tensor fails instead of staying random.
    strict_load: bool = False

    def __init__(
        self,
        model: str | None = None,
        transcription_delay_ms: int | None = None,
        language: str | None = None,
        max_decode_tokens: int = 64,
        max_steps: int = 4096,
        patience: int = 2,
        timing_offset_ms: float | None = None,
        **options,
    ):
        self.model = model or "nvidia/nemotron-speech-streaming-en-0.6b"
        self.timing_offset_ms = (
            float(timing_offset_ms)
            if timing_offset_ms is not None
            else self._default_timing_offset_ms()
        )
        self.transcription_delay_ms = transcription_delay_ms
        self.language = language
        self.max_decode_tokens = int(max_decode_tokens)
        self.max_steps = int(max_steps)
        self.patience = int(patience)
        self._extra = dict(options)
        self.latency_ms = transcription_delay_ms
        self._m = None
        self._session = None
        self._session_kwargs: dict = {}
        self._resampler: StreamResampler | None = None
        self._native_sr = SAMPLE_RATE
        self._kind = "generic"
        self._frame_s = 0.08
        self._fed_s = 0.0  # native audio fed this utterance, seconds
        self._tl = CharTimeline()
        self._reset_text()

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def load(self) -> None:
        if self._m is not None:
            return
        from mlx_audio.stt import load as load_stt

        source = self._load_source()
        # A model the registry lists is always the revision it pins.
        m = load_stt(
            source,
            strict=self.strict_load,
            **{**models.pin(source), **self._load_kwargs()},
        )
        if not hasattr(m, "create_streaming_session"):
            raise TypeError(
                f"{self.model}: mlx-audio model {type(m).__module__} has no "
                "create_streaming_session(); it cannot be streamed"
            )
        self._m = m
        params = inspect.signature(m.create_streaming_session).parameters
        accepts_any = any(p.kind is p.VAR_KEYWORD for p in params.values())
        wanted = dict(self._extra)
        if self.transcription_delay_ms is not None:
            wanted["transcription_delay_ms"] = self.transcription_delay_ms
        if self.language is not None:
            wanted["language"] = self.language
        self._session_kwargs = {
            k: v for k, v in wanted.items() if accepts_any or k in params
        }
        session = self._new_session()
        self._native_sr = int(getattr(session, "input_sample_rate", SAMPLE_RATE))
        self._resampler = (
            StreamResampler(SAMPLE_RATE, self._native_sr)
            if self._native_sr != SAMPLE_RATE
            else None
        )
        self._kind = self._classify(session)
        self.emits_eou = self._kind == "voxtral"
        self.latency_ms = self._infer_latency(session)
        self._session = session
        self.emits_timings = self._tap(session) is not None
        if self.emits_timings:
            try:
                pre, enc = m.preprocessor_config, m.encoder_config
                self._frame_s = (
                    enc.subsampling_factor * pre.hop_length / pre.sample_rate
                )
            except AttributeError:
                self._frame_s = 0.08

    def reset(self) -> None:
        self._reset_text()
        if self._resampler is not None:
            self._resampler.reset()
        if self._m is None:
            return
        s = self._session
        if s is not None and hasattr(s, "reset"):
            s.reset()
            tap = getattr(s, "model", None)
            if isinstance(tap, _JointTap):
                tap.reset()
        else:
            self._session = self._new_session()
            self._tap(self._session)

    def close(self) -> None:
        self._session = None
        self._m = None

    def describe(self) -> dict:
        d = super().describe()
        d.update(
            transcription_delay_ms=self.transcription_delay_ms,
            language=self.language,
            session=self._kind,
        )
        return d

    # ------------------------------------------------------------------
    # Streaming
    # ------------------------------------------------------------------

    def accept(self, audio: np.ndarray) -> list[ASRUpdate]:
        if self._m is None:
            self.load()
        pcm = np.asarray(audio, dtype=np.float32).reshape(-1)
        if self._resampler is not None:
            pcm = self._resampler(pcm)
        if pcm.size == 0:
            return []
        updates: list[ASRUpdate] = []
        step = int(_MAX_FEED_S * self._native_sr)
        for i in range(0, pcm.size, step):
            piece = pcm[i : i + step]
            if self._session is None or self._session.done:
                # Previous session ended on a model EOS: continue in a new one.
                self._session = self._new_session()
                self._tap(self._session)
                self._segment_break = bool(self._text)
            self._session.feed(piece)
            self._fed_s += piece.size / self._native_sr
            updates.extend(self._drain(final=False))
        return updates

    def flush(self) -> list[ASRUpdate]:
        if self._m is None or self._session is None:
            return []
        s = self._session
        if s.done:
            return []
        s.close()
        return self._drain(final=True)

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    def _reset_text(self) -> None:
        self._text = ""  # emitted text of this utterance
        self._pending_prefix = ""  # held back while it may be a language tag
        self._segment_break = False
        self._ws = ""  # trailing whitespace held back until more text follows
        self._fed_s = 0.0
        self._tl.reset()

    def _default_timing_offset_ms(self) -> float:
        return DEFAULT_TIMING_OFFSETS_MS.get(self.model, FALLBACK_TIMING_OFFSET_MS)

    def _tap(self, session) -> _JointTap | None:
        """Install the frame-recording proxy on a Nemotron session (once)."""
        if self._kind != "nemotron":
            return None
        m = getattr(session, "model", None)
        if isinstance(m, _JointTap):
            return m
        if m is None or not hasattr(m, "joint") or not hasattr(session, "_frame"):
            return None
        tap = _JointTap(m, session)
        session.model = tap
        return tap

    def _load_source(self) -> str:
        """Path or repo handed to ``mlx_audio.stt.load`` (subclasses may convert)."""
        return self.model

    def _load_kwargs(self) -> dict:
        """Hook: extra keyword arguments for ``mlx_audio.stt.load``."""
        return {}

    def _filter_deltas(self, deltas: list[str], session) -> tuple[list[str], bool]:
        """Hook: drop control tokens from raw deltas; return (deltas, eou)."""
        return deltas, False

    def _filter_tokens(
        self, tokens: list[tuple[str, float, float]], session
    ) -> tuple[list[tuple[str, float, float]], bool]:
        """Hook: like :meth:`_filter_deltas` on ``(text, start, end)`` tokens.

        The default runs :meth:`_filter_deltas` and keeps the times when it
        returns one delta per token (else the times of the last token)."""
        texts = [t[0] for t in tokens]
        out, eou = self._filter_deltas(texts, session)
        if out == texts:
            return tokens, eou
        if len(out) == len(tokens):
            return [(o, t[1], t[2]) for o, t in zip(out, tokens)], eou
        last = tokens[-1][1:] if tokens else (0.0, 0.0)
        return [(o, *last) for o in out], eou

    def _step_tokens(self, s, budget: int) -> list[tuple[str, float, float]]:
        """One ``step``; returns its deltas as ``(text, start, end)`` (times in
        seconds on the session clock, offset applied; 0 when untimed)."""
        tap = getattr(s, "model", None) if self.emits_timings else None
        if not isinstance(tap, _JointTap):
            return [(d, 0.0, 0.0) for d in s.step(max_decode_tokens=budget)]
        has_text = bool(getattr(s, "_has_text", False))
        tap.clear()
        out = s.step(max_decode_tokens=budget)
        if not out:
            tap.clear()
            return []
        pieces = tap.replay(has_text)
        if [p[0] for p in pieces] == list(out):
            frames = [p[1] for p in pieces]
        else:  # replay disagrees with the session: coarse fallback
            frames = [tap.frames[-1] if tap.frames else 0] * len(out)
        tap.clear()
        off, fs, hi = self.timing_offset_ms / 1000.0, self._frame_s, self._fed_s
        return [
            (d, shift(f * fs, off, hi), shift((f + 1) * fs, off, hi))
            for d, f in zip(out, frames)
        ]

    def _new_session(self):
        return self._m.create_streaming_session(**self._session_kwargs)

    @staticmethod
    def _classify(session) -> str:
        name = type(session).__name__.lower()
        if "nemotron" in name and hasattr(session, "_encoded"):
            return "nemotron"
        if "voxtral" in name and hasattr(session, "_n_adapter"):
            return "voxtral"
        return "generic"

    def _infer_latency(self, session) -> int | None:
        if self.transcription_delay_ms is not None:
            return int(self.transcription_delay_ms)
        try:
            if self._kind == "nemotron":
                ctx = list(session.att_context_size)
                if len(ctx) == 3:  # buffered [left, chunk, right]
                    return (ctx[1] + ctx[2]) * 80
                return (ctx[1] + 1) * 80
            if self._kind == "voxtral":
                return int(self._m.config.transcription_delay_ms)
        except (AttributeError, TypeError, ValueError, IndexError):
            return None  # unknown implementation: latency stays unreported
        return None

    def _has_pending_work(self, s) -> bool | None:
        """True/False if the session's queues are known, else None."""
        try:
            if self._kind == "nemotron":
                return bool(s._audio) or bool(s._encoded)
            if self._kind == "voxtral":
                if s._audio_q:
                    return True
                if not s._prefilled:
                    return s._n_adapter() >= s._prompt_len
                return s._n_adapter() > s._pos
        except AttributeError:
            self._kind = "generic"  # implementation changed: fall back
        return None

    def _drain(self, final: bool) -> list[ASRUpdate]:
        s = self._session
        deltas: list[str] = []
        empty = 0
        budget = max(self.max_decode_tokens, 1)
        eou = False
        timed = self.emits_timings
        for _ in range(self.max_steps):
            out = self._step_tokens(s, budget)
            if out:
                out, tok_eou = self._filter_tokens(out, s)
                eou = eou or tok_eou
                for d, t0, t1 in out:
                    deltas.append(d)
                    if timed:
                        self._tl.push(d, t0, t1)
            if s.done:
                eou = eou or not final  # model EOS mid-stream
                break
            if final:
                continue  # closed: step until done (bounded by max_steps)
            pending = self._has_pending_work(s)
            if pending is None:
                empty = 0 if out else empty + 1
                if empty >= self.patience:
                    break
            elif not pending:
                break
        text = self._clean("".join(deltas))
        updates: list[ASRUpdate] = []
        if text or eou:
            updates.append(
                ASRUpdate(
                    delta=text,
                    eou=eou and self.emits_eou,
                    timings=self._tl.take(text) if timed and text else None,
                )
            )
        if final and self._pending_prefix:
            # Stream ended while holding a tag-like prefix: release it.
            rest = _WS_RE.sub(" ", self._pending_prefix).strip()
            self._pending_prefix = ""
            if rest and self._text:
                rest = " " + rest
            if rest:
                self._text += rest
                updates.append(
                    ASRUpdate(
                        delta=rest, timings=self._tl.take(rest) if timed else None
                    )
                )
        return updates

    def _clean(self, delta: str) -> str:
        """Normalise one batch of raw deltas into append-only output text.

        Strips a leading language tag and leading whitespace per utterance,
        collapses whitespace runs (also across delta boundaries) and holds
        trailing whitespace back until more text follows, so the utterance
        text never ends in a space.
        """
        if not delta:
            return ""
        if not self._text:
            buf = self._pending_prefix + delta
            lead = buf.lstrip()
            if lead.startswith(("<", "[")) and not any(c in lead for c in ">]"):
                self._pending_prefix = buf  # may be a tag split across deltas
                return ""
            self._pending_prefix = ""
            tag = _TAG_RE.match(buf)
            if tag:
                self._tl.drop(_n_nonspace(tag.group(0)))
            delta = (buf[tag.end() :] if tag else buf).lstrip()
            if not delta:
                return ""
        elif self._segment_break:
            delta = " " + delta.lstrip()
        self._segment_break = False
        delta = _WS_RE.sub(" ", self._ws + delta)
        if self._text.endswith(" "):  # cannot happen, but keep output clean
            delta = delta.lstrip()
        body = delta.rstrip()
        self._ws = delta[len(body) :] and " "
        self._text += body
        return body
