"""
© 2025–2026, Stefan Webb. Some Rights Reserved.

Except where otherwise noted, this work is licensed under a
Creative Commons Attribution-ShareAlike 4.0 International License
https://creativecommons.org/licenses/by-sa/4.0/deed.en

STT-batch backends — one class per recognition model.

A backend is constructed from its model and options, loaded once on the
server's worker thread, then given one decoded file at a time (16 kHz mono
float32, see :mod:`named_pipes.stt_batch.decode`). It sends what it finds
through a :class:`JobContext`, never to a client: the server checks the
segments, numbers them, maps speakers and writes the files.
"""

import dataclasses
import logging
import math
import platform
import sys
import threading
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any

import numpy as np

from named_pipes import models
from named_pipes.stt.pipeline.base import (
    SAMPLE_RATE,
    VAD,
    TokenTiming,
    WordTiming,
    tokens_to_words,
)
from named_pipes.stt_batch.pieces import plan_pieces

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class Capabilities:
    """What a backend can do. The server refuses or ignores what it lacks."""

    diarization: bool = False
    vocabulary: bool = False
    confidence: bool = False
    language_detection: bool = False
    #: The backend times every word itself. Without it, a segment may come
    #: with no words, and the server times them with the forced aligner.
    word_times: bool = True


@dataclass(frozen=True)
class Word:
    word: str
    #: Seconds from the start of the file.
    start: float
    end: float
    confidence: float | None = None


@dataclass(frozen=True)
class Segment:
    start: float
    end: float
    text: str
    #: Every word of ``text`` with its times. Empty only from a backend
    #: without the ``word_times`` capability: the server then times the words.
    words: list[Word]
    #: The backend's own label; the server maps labels to ``S1``, ``S2``, ...
    speaker: str | None = None
    language: str | None = None


@dataclass(frozen=True)
class TranscribeOptions:
    #: The language the client asked for; ``None`` to detect it.
    language: str | None = None
    diarize: bool = False
    num_speakers: int | None = None
    #: Words and names to expect; ``None`` for no hint.
    vocabulary: list[str] | None = None


class JobContext(ABC):
    """Where a backend sends a job's results.

    A backend checks :attr:`cancel_event` between steps and returns without
    calling the context again once it is set. Calls made after a job is
    cancelled are ignored.
    """

    cancel_event: threading.Event

    @abstractmethod
    def progress(self, done_s: float, total_s: float | None) -> None:
        """*done_s* seconds of the input have been transcribed."""

    @abstractmethod
    def segment(self, seg: Segment) -> None:
        """One final segment; segments come in order of ``start``."""

    @abstractmethod
    def failed(self, start: float, end: float, message: str) -> None:
        """The span ``[start, end]`` could not be transcribed; the job goes on."""

    @abstractmethod
    def language(self, code: str) -> None:
        """The language the backend detected."""


class STTBatchBackend(ABC):
    """A recognition model. Constructed cheaply; :meth:`load` does the work."""

    name: str
    capabilities: Capabilities
    license: str
    runtime: str
    description: str
    default_model: str | None = None
    #: Language codes the backend accepts; empty for any.
    languages: tuple[str, ...] = ()

    def __init__(self, model: str | None, options: dict):
        self.model = model or self.default_model
        self.options = options

    @classmethod
    def check_model(cls, model: str | None) -> None:
        """Raise ``ValueError`` if *model* can't be this backend's model.

        Called when the server's config is validated, before anything loads.
        """

    @abstractmethod
    def load(self) -> None:
        """Load the model. Runs on the thread that will run every job."""

    @abstractmethod
    def transcribe(
        self,
        audio: np.ndarray,
        duration_s: float,
        options: TranscribeOptions,
        ctx: JobContext,
    ) -> None:
        """Transcribe *audio* (16 kHz mono float32), sending results to *ctx*."""


# ---------------------------------------------------------------------------
# Stub: a fixed transcript, for tests and for building clients without a model
# ---------------------------------------------------------------------------

STUB_DURATION_S = 6.0


def _words(text: str, start: float, end: float, confidence: float | None):
    """*text* split into words spread evenly over ``[start, end]``."""
    parts = text.split()
    step = (end - start) / len(parts)
    return [
        Word(w, start + i * step, start + (i + 1) * step, confidence)
        for i, w in enumerate(parts)
    ]


#: The stub's transcript: two speakers taking turns over ``STUB_DURATION_S``.
STUB_SEGMENTS: tuple[Segment, ...] = tuple(
    Segment(start, end, text, _words(text, start, end, conf), speaker)
    for start, end, text, speaker, conf in (
        (0.0, 1.4, "Hello and welcome.", "A", 0.9),
        (1.6, 2.9, "Thanks for having me.", "B", None),
        (3.1, 4.4, "Shall we begin?", "A", 0.8),
        (4.6, 5.9, "Yes, let's start.", "B", None),
    )
)


class StubBackend(STTBatchBackend):
    """Returns the same 6 s conversation for any file, without listening to it.

    Times are scaled down to fit a file shorter than 6 s.

    Options (``STTBatchConfig.backend_kwargs``):

    - ``step_delay_s``: seconds to wait between segments (default 0).
    - ``fail_load``: if set, :meth:`load` raises ``RuntimeError`` with it.
    - ``capabilities``: overrides of single capabilities, e.g.
      ``{"diarization": False}``. With ``{"word_times": False}`` its
      segments come without words, for the server's aligner to time.
    - ``fail_span``: report the second segment's span as failed.
    - ``no_speech``: send nothing, as for a silent file.
    - ``fail_all``: report every span as failed.
    """

    name = "stub"
    capabilities = Capabilities(
        diarization=True,
        vocabulary=True,
        confidence=True,
        language_detection=True,
    )
    license = "Apache-2.0"
    runtime = "python"
    description = "Fixed 6 s conversation (two speakers) for tests; ignores the audio."
    default_model = None
    languages = ("en", "de", "fr", "es")

    def __init__(self, model: str | None, options: dict):
        super().__init__(model, options)
        self._step_delay_s = float(options.get("step_delay_s", 0.0))
        self._fail_load: str | None = options.get("fail_load")
        self._fail_span = bool(options.get("fail_span", False))
        self._no_speech = bool(options.get("no_speech", False))
        self._fail_all = bool(options.get("fail_all", False))
        overrides = options.get("capabilities") or {}
        if overrides:
            self.capabilities = dataclasses.replace(
                type(self).capabilities, **overrides
            )

    def load(self) -> None:
        if self._fail_load:
            raise RuntimeError(self._fail_load)

    def transcribe(
        self,
        audio: np.ndarray,
        duration_s: float,
        options: TranscribeOptions,
        ctx: JobContext,
    ) -> None:
        if options.language is None:
            ctx.language("en")
        if self._no_speech or duration_s <= 0:
            ctx.progress(duration_s, duration_s)
            return
        scale = min(1.0, duration_s / STUB_DURATION_S)
        for i, seg in enumerate(STUB_SEGMENTS):
            if i and self._step_delay_s:
                ctx.cancel_event.wait(self._step_delay_s)
            if ctx.cancel_event.is_set():
                return
            start, end = seg.start * scale, seg.end * scale
            if self._fail_all or (self._fail_span and i == 1):
                ctx.failed(start, end, "the stub was told to fail this span")
            else:
                ctx.segment(
                    Segment(
                        start,
                        end,
                        seg.text,
                        [
                            Word(w.word, w.start * scale, w.end * scale, w.confidence)
                            for w in seg.words
                        ]
                        if self.capabilities.word_times
                        else [],
                        seg.speaker,
                        options.language,
                    )
                )
            ctx.progress(end, duration_s)


# ---------------------------------------------------------------------------
# Parakeet: NVIDIA Parakeet TDT 0.6B through parakeet-mlx, on Apple silicon
# ---------------------------------------------------------------------------

#: Parakeet TDT 0.6B v3's languages.
_PARAKEET_LANGUAGES = (
    "bg", "cs", "da", "de", "el", "en", "es", "et", "fi", "fr", "hr", "hu", "it",
    "lt", "lv", "mt", "nl", "pl", "pt", "ro", "ru", "sk", "sl", "sv", "uk",
)  # fmt: skip
#: Silence appended to each piece: Parakeet emits nothing for audio that ends
#: mid-word.
_PAD_S = 0.2


class ParakeetBackend(STTBatchBackend):
    """Parakeet TDT, one offline pass per piece of the file.

    The file is cut at silences into pieces of at most ``max_piece_s``
    (:mod:`named_pipes.stt_batch.pieces`); pieces without speech are skipped.
    Times are counted from the start of the file. A word's confidence is the
    geometric mean of its tokens' confidences. The model reports no language.

    Options (``STTBatchConfig.backend_kwargs``):

    - ``max_piece_s``: the longest piece sent to the model (default 120).
    - ``vad``: the VAD that finds silences, any name in
      ``named_pipes.stt.pipeline.registry`` (default ``"silero"``).
    - ``dtype``: ``"bfloat16"`` (default), ``"float16"`` or ``"float32"``.
    """

    name = "parakeet"
    capabilities = Capabilities(
        diarization=False,
        vocabulary=False,
        confidence=True,
        language_detection=False,
    )
    license = "CC-BY-4.0 weights (credit NVIDIA); parakeet-mlx Apache-2.0"
    runtime = "mlx"
    description = (
        "NVIDIA Parakeet TDT 0.6B through parakeet-mlx: offline, the file cut "
        "at silences."
    )
    default_model = "mlx-community/parakeet-tdt-0.6b-v3"
    languages = _PARAKEET_LANGUAGES

    def __init__(self, model: str | None, options: dict):
        super().__init__(model, options)
        self.max_piece_s = float(options.get("max_piece_s", 120.0))
        if not self.max_piece_s > 0:
            raise ValueError(f"max_piece_s must be above 0, not {self.max_piece_s}")
        self._vad_name = str(options.get("vad", "silero"))
        self._dtype = str(options.get("dtype", "bfloat16"))
        self._pad = np.zeros(int(_PAD_S * SAMPLE_RATE), np.float32)
        self._vad: VAD | None = None
        # parakeet-mlx's model, mlx.core and get_logmel, once loaded.
        self._m: Any = None
        self._mx: Any = None
        self._get_logmel: Any = None

    def load(self) -> None:
        if sys.platform != "darwin" or platform.machine() != "arm64":
            raise RuntimeError(
                "the parakeet backend needs macOS on Apple silicon (parakeet-mlx "
                f"runs on MLX); this is {sys.platform} on {platform.machine()}"
            )
        import mlx.core as mx
        from parakeet_mlx import from_pretrained
        from parakeet_mlx.audio import get_logmel

        from named_pipes.stt.pipeline import registry

        # parakeet-mlx takes no revision: a model the registry lists is
        # fetched at the commit it pins, and loaded from that folder.
        pinned = models.pinned_files(self.model, ("config.json", "model.safetensors"))
        m = from_pretrained(pinned or self.model, dtype=getattr(mx, self._dtype))
        sr = m.preprocessor_config.sample_rate
        if sr != SAMPLE_RATE:
            raise ValueError(f"{self.model}: expected a 16 kHz model, got {sr} Hz")
        vad = registry.build("vad", self._vad_name)
        vad.load()
        self._mx, self._get_logmel, self._m, self._vad = mx, get_logmel, m, vad

    def transcribe(
        self,
        audio: np.ndarray,
        duration_s: float,
        options: TranscribeOptions,
        ctx: JobContext,
    ) -> None:
        if audio.size == 0:
            ctx.progress(duration_s, duration_s)
            return
        assert self._vad is not None, "load() first"
        last_start: float | None = None
        for piece in plan_pieces(audio, self._vad, self.max_piece_s):
            if ctx.cancel_event.is_set():
                return
            start_s, end_s = piece.start / SAMPLE_RATE, piece.end / SAMPLE_RATE
            if piece.speech:
                samples = np.concatenate([audio[piece.start : piece.end], self._pad])
                try:
                    sentences = self._recognize(samples)
                except Exception as exc:
                    if ctx.cancel_event.is_set():
                        return
                    ctx.failed(start_s, end_s, str(exc) or type(exc).__name__)
                else:
                    if ctx.cancel_event.is_set():
                        return
                    for seg in self._segments(
                        sentences, start_s, end_s, duration_s, options.language
                    ):
                        if last_start is not None and seg.start < last_start:
                            seg = _not_before(seg, last_start)
                        last_start = seg.start
                        ctx.segment(seg)
            ctx.progress(end_s, duration_s)

    def _recognize(self, samples: np.ndarray) -> list:
        """One model pass over *samples*; the sentences parakeet-mlx found."""
        assert self._m is not None and self._mx is not None
        mx = self._mx
        try:
            mel = self._get_logmel(mx.array(samples), self._m.preprocessor_config)
            return self._m.generate(mel)[0].sentences
        finally:
            mx.clear_cache()

    @staticmethod
    def _segments(
        sentences: list,
        piece_start_s: float,
        piece_end_s: float,
        duration_s: float,
        language: str | None,
    ) -> list[Segment]:
        """One segment per sentence with words, its times counted from the
        start of the file and kept inside the piece."""
        hi = max(piece_start_s, min(piece_end_s, duration_s))

        def clamp(t: float) -> float:
            return min(max(t + piece_start_s, piece_start_s), hi)

        out = []
        for sentence in sentences:
            text = sentence.text.strip()
            if not text:
                continue
            tokens = []
            for t in sentence.tokens:
                start, end = clamp(t.start), clamp(t.end)
                tokens.append(TokenTiming(t.text, start, max(end, start)))
            words = tokens_to_words(tokens)
            if not words:
                continue
            confidences = _word_confidences(sentence.tokens, words)
            out.append(
                Segment(
                    start=words[0].start,
                    end=words[-1].end,
                    text=text,
                    words=[
                        Word(w.word, w.start, w.end, c)
                        for w, c in zip(words, confidences, strict=True)
                    ],
                    speaker=None,
                    language=language,
                )
            )
        return out


def _word_confidences(tokens: list, words: list[WordTiming]) -> list[float | None]:
    """The geometric mean of the confidences of each word's tokens.

    Walks the non-blank tokens as :func:`tokens_to_words` does, adding them to
    the current word until their joined text is the word. ``None`` for a word
    with a token that has no confidence.
    """
    rest = iter(t for t in tokens if t.text.strip())
    out: list[float | None] = []
    for word in words:
        text = ""
        confs: list[float | None] = []
        for t in rest:
            text += t.text
            confs.append(getattr(t, "confidence", None))
            if text.strip() == word.word:
                break
        if not confs or any(c is None for c in confs):
            out.append(None)
            continue
        clamped = [min(max(float(c), 0.0), 1.0) for c in confs if c is not None]
        out.append(math.prod(clamped) ** (1 / len(clamped)))
    return out


def _not_before(seg: Segment, t: float) -> Segment:
    """*seg* with every time below *t* raised to *t*."""
    return dataclasses.replace(
        seg,
        start=max(seg.start, t),
        end=max(seg.end, t),
        words=[
            dataclasses.replace(w, start=max(w.start, t), end=max(w.end, t))
            for w in seg.words
        ],
    )


# Built on the classes above, so imported here, once they exist.
from named_pipes.stt_batch.mlx_backend import MLXAudioBackend

BACKENDS: dict[str, type[STTBatchBackend]] = {
    StubBackend.name: StubBackend,
    ParakeetBackend.name: ParakeetBackend,
    MLXAudioBackend.name: MLXAudioBackend,
}


def create_backend(name: str, model: str | None, options: dict) -> STTBatchBackend:
    """Build the backend called *name*; ``ValueError`` if there is none."""
    cls = BACKENDS.get(name)
    if cls is None:
        raise ValueError(
            f"unknown STT-batch backend {name!r}; known backends: {', '.join(BACKENDS)}"
        )
    return cls(model, dict(options))
