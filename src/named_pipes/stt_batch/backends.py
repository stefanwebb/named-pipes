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
import threading
from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class Capabilities:
    """What a backend can do. The server refuses or ignores what it lacks."""

    diarization: bool = False
    vocabulary: bool = False
    confidence: bool = False
    language_detection: bool = False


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
      ``{"diarization": False}``.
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
                        ],
                        seg.speaker,
                        options.language,
                    )
                )
            ctx.progress(end, duration_s)


BACKENDS: dict[str, type[STTBatchBackend]] = {
    StubBackend.name: StubBackend,
}


def create_backend(name: str, model: str | None, options: dict) -> STTBatchBackend:
    """Build the backend called *name*; ``ValueError`` if there is none."""
    cls = BACKENDS.get(name)
    if cls is None:
        raise ValueError(
            f"unknown STT-batch backend {name!r}; known backends: {', '.join(BACKENDS)}"
        )
    return cls(model, dict(options))
