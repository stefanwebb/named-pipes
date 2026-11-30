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

Caveats: everything runs on the caller's thread (mlx-audio allows ``feed`` on
another thread, but this pipeline keeps all Metal work on one). Nemotron
sessions refuse more than 30 s of queued input, so very large ``accept`` calls
are fed in slices with decoding in between.
"""

from __future__ import annotations

import inspect
import re

import numpy as np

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
        **options,
    ):
        self.model = model or "nvidia/nemotron-speech-streaming-en-0.6b"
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
        self._reset_text()

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def load(self) -> None:
        if self._m is not None:
            return
        from mlx_audio.stt import load as load_stt

        m = load_stt(
            self._load_source(), strict=self.strict_load, **self._load_kwargs()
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

    def reset(self) -> None:
        self._reset_text()
        if self._resampler is not None:
            self._resampler.reset()
        if self._m is None:
            return
        s = self._session
        if s is not None and hasattr(s, "reset"):
            s.reset()
        else:
            self._session = self._new_session()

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
                self._segment_break = bool(self._text)
            self._session.feed(piece)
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

    def _load_source(self) -> str:
        """Path or repo handed to ``mlx_audio.stt.load`` (subclasses may convert)."""
        return self.model

    def _load_kwargs(self) -> dict:
        """Hook: extra keyword arguments for ``mlx_audio.stt.load``."""
        return {}

    def _filter_deltas(self, deltas: list[str], session) -> tuple[list[str], bool]:
        """Hook: drop control tokens from raw deltas; return (deltas, eou)."""
        return deltas, False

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
        for _ in range(self.max_steps):
            out = s.step(max_decode_tokens=budget)
            if out:
                out, tok_eou = self._filter_deltas(out, s)
                eou = eou or tok_eou
                deltas.extend(out)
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
            updates.append(ASRUpdate(delta=text, eou=eou and self.emits_eou))
        if final and self._pending_prefix:
            # Stream ended while holding a tag-like prefix: release it.
            rest = _WS_RE.sub(" ", self._pending_prefix).strip()
            self._pending_prefix = ""
            if rest and self._text:
                rest = " " + rest
            if rest:
                self._text += rest
                updates.append(ASRUpdate(delta=rest))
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
            delta = _TAG_RE.sub("", buf, count=1).lstrip()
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
