"""
© 2025–2026, Stefan Webb. Some Rights Reserved.

Except where otherwise noted, this work is licensed under a
Creative Commons Attribution-ShareAlike 4.0 International License
https://creativecommons.org/licenses/by-sa/4.0/deed.en

AMT backends — one class per transcription model.

A backend is constructed from its model and options, loaded once on the
server's worker thread, then asked to transcribe one file at a time. It sends
what it finds through a :class:`JobContext`, never to a client: the server
checks, slices and forwards it, and writes the MIDI file.
"""

import dataclasses
import threading
from abc import ABC, abstractmethod
from dataclasses import dataclass


@dataclass(frozen=True)
class Capabilities:
    """What a backend's output holds. The server nulls what it lacks."""

    velocity: bool = False
    multitrack: bool = False
    drums: bool = False
    confidence: bool = False
    instrument_hint: bool = False
    progressive: bool = False


@dataclass(frozen=True)
class Track:
    id: int
    name: str
    program: int
    is_drum: bool


@dataclass(frozen=True)
class Note:
    onset: float
    offset: float
    pitch: int
    velocity: int | None
    track: int
    conf: float | None


@dataclass(frozen=True)
class TranscribeOptions:
    #: Instruments the client expects in the piece; ``None`` for no hint.
    instruments: list[str] | None = None


class JobContext(ABC):
    """Where a backend sends a job's results, in order.

    A backend checks :attr:`cancel_event` between steps and returns without
    calling the context again once it is set. Calls made after a job is
    cancelled are ignored.
    """

    cancel_event: threading.Event

    @abstractmethod
    def started(self, duration_s: float | None) -> None:
        """The job has begun; *duration_s* is the input's length, if known."""

    @abstractmethod
    def progress(self, done_s: float, total_s: float | None) -> None:
        """*done_s* seconds of the input have been transcribed."""

    @abstractmethod
    def tracks(self, tracks: list[Track]) -> None:
        """The tracks of the piece. Called once, before any notes."""

    @abstractmethod
    def notes(self, t0: float, t1: float, notes: list[Note]) -> None:
        """Every note with an onset in ``[t0, t1]``; batches come in time order."""


class AMTBackend(ABC):
    """A transcription model. Constructed cheaply; :meth:`load` does the work."""

    name: str
    capabilities: Capabilities
    license: str
    runtime: str
    description: str
    default_model: str | None = None
    #: Instrument names accepted as hints; empty without ``instrument_hint``.
    instruments: tuple[str, ...] = ()

    def __init__(self, model: str | None, options: dict):
        self.model = model or self.default_model
        self.options = options

    @abstractmethod
    def load(self) -> None:
        """Load the model. Runs on the thread that will run every job."""

    @abstractmethod
    def transcribe(
        self, path: str, options: TranscribeOptions, ctx: JobContext
    ) -> None:
        """Transcribe the audio file at *path*, sending results to *ctx*."""


# ---------------------------------------------------------------------------
# Stub: a fixed piece, for tests and for building clients without a model
# ---------------------------------------------------------------------------

STUB_DURATION_S = 4.0
STUB_TRACKS = (Track(0, "Piano", 0, False), Track(1, "Drums", 0, True))
#: ``(t0, t1, notes)`` of each batch the stub sends.
STUB_BATCHES: tuple[tuple[float, float, tuple[Note, ...]], ...] = (
    (
        0.0,
        2.0,
        (
            Note(0.0, 0.1, 36, 100, 1, 0.9),
            Note(0.0, 0.5, 60, 90, 0, 0.9),
            Note(0.5, 1.0, 64, 80, 0, 0.9),
            Note(1.0, 1.1, 38, 100, 1, 0.9),
        ),
    ),
    (
        2.0,
        4.0,
        (
            Note(2.0, 2.1, 36, 100, 1, 0.9),
            Note(2.0, 2.5, 67, 85, 0, 0.9),
            Note(3.0, 3.1, 38, 100, 1, 0.9),
            Note(3.0, 3.9, 72, 70, 0, 0.9),
        ),
    ),
)


class StubBackend(AMTBackend):
    """Returns the same 4 s piece for any file, without opening it.

    Options (``AMTConfig.backend_kwargs``):

    - ``step_delay_s``: seconds to wait between steps (default 0).
    - ``fail_load``: if set, :meth:`load` raises ``RuntimeError`` with it.
    - ``capabilities``: overrides of single capabilities, e.g.
      ``{"velocity": False}``.
    """

    name = "stub"
    capabilities = Capabilities(
        velocity=True,
        multitrack=True,
        drums=True,
        confidence=True,
        instrument_hint=True,
        progressive=True,
    )
    license = "Apache-2.0"
    runtime = "python"
    description = "Fixed 4 s piece (piano and drums) for tests; reads no audio."
    default_model = None
    instruments = ("piano", "bass", "guitar", "drums", "vocals")

    def __init__(self, model: str | None, options: dict):
        super().__init__(model, options)
        self._step_delay_s = float(options.get("step_delay_s", 0.0))
        self._fail_load: str | None = options.get("fail_load")
        overrides = options.get("capabilities") or {}
        if overrides:
            self.capabilities = dataclasses.replace(
                type(self).capabilities, **overrides
            )

    def load(self) -> None:
        if self._fail_load:
            raise RuntimeError(self._fail_load)

    def transcribe(
        self, path: str, options: TranscribeOptions, ctx: JobContext
    ) -> None:
        (t0a, t1a, batch1), (t0b, t1b, batch2) = STUB_BATCHES
        steps = (
            lambda: ctx.started(STUB_DURATION_S),
            lambda: ctx.progress(0.0, STUB_DURATION_S),
            lambda: ctx.tracks(list(STUB_TRACKS)),
            lambda: ctx.cancel_event.wait(self._step_delay_s),
            lambda: ctx.notes(t0a, t1a, list(batch1)),
            lambda: ctx.progress(t1a, STUB_DURATION_S),
            lambda: ctx.cancel_event.wait(self._step_delay_s),
            lambda: ctx.notes(t0b, t1b, list(batch2)),
            lambda: ctx.progress(STUB_DURATION_S, STUB_DURATION_S),
        )
        for step in steps:
            if ctx.cancel_event.is_set():
                return
            step()


BACKENDS: dict[str, type[AMTBackend]] = {StubBackend.name: StubBackend}


def create_backend(name: str, model: str | None, options: dict) -> AMTBackend:
    """Build the backend called *name*; ``ValueError`` if there is none."""
    cls = BACKENDS.get(name)
    if cls is None:
        raise ValueError(
            f"unknown AMT backend {name!r}; known backends: {', '.join(BACKENDS)}"
        )
    return cls(model, dict(options))
