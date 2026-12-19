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
import logging
import threading
from abc import ABC, abstractmethod
from dataclasses import dataclass

log = logging.getLogger(__name__)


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


# ---------------------------------------------------------------------------
# Dettato: multi-instrument transcription with drums and velocities (PyTorch)
# ---------------------------------------------------------------------------

DETTATO_MODEL = "kobimusic/dettato"


def pick_device(
    requested: str | None, mps_available: bool, cuda_available: bool
) -> str:
    """The device to run on: *requested* if given, else MPS, then CUDA, then CPU."""
    if requested:
        return requested
    if mps_available:
        return "mps"
    if cuda_available:
        return "cuda"
    return "cpu"


def _default_device(requested: str | None) -> str:
    import torch

    return pick_device(
        requested, torch.backends.mps.is_available(), torch.cuda.is_available()
    )


def _from_result(tracks) -> tuple[list[Track], list[Note]]:
    """Dettato's tracks as :class:`Track` s, and all their notes sorted by onset.

    *tracks* are objects with ``name``, ``program``, ``is_drum`` and ``notes``
    (rows of onset, end, pitch, velocity). No tracks gives one empty piano
    track: the server needs at least one.
    """
    out_tracks: list[Track] = []
    notes: list[Note] = []
    for i, track in enumerate(tracks):
        out_tracks.append(
            Track(
                id=i,
                name=str(track.name),
                program=int(track.program),
                is_drum=bool(track.is_drum),
            )
        )
        for onset, end, pitch, velocity in track.notes:
            onset = float(onset)
            notes.append(
                Note(
                    onset=onset,
                    offset=max(float(end), onset),
                    pitch=int(round(pitch)),
                    velocity=min(127, max(1, int(round(velocity)))),
                    track=i,
                    conf=None,
                )
            )
    if not out_tracks:
        out_tracks.append(Track(0, "Piano", 0, False))
    # A stable sort: notes with the same onset keep their track order.
    notes.sort(key=lambda n: n.onset)
    return out_tracks, notes


def _duration_s(path: str) -> float | None:
    """The length of the audio file at *path*; ``None`` if soundfile can't read it."""
    try:
        import soundfile

        return float(soundfile.info(path).duration)
    except Exception:
        return None


class DettatoBackend(AMTBackend):
    """Dettato (https://pypi.org/project/dettato/): one track per instrument,
    plus drums, with velocities.

    Options (``AMTConfig.backend_kwargs``):

    - ``device``: the PyTorch device (default MPS, then CUDA, then CPU).

    The weights download from the Hugging Face Hub on the first load;
    ``DETTATO_WEIGHTS`` loads them from disk instead. Dettato reports no
    progress while it runs, so a job sends its notes once the model call
    returns, and a cancel takes effect only then.
    """

    name = "dettato"
    capabilities = Capabilities(
        velocity=True,
        multitrack=True,
        drums=True,
        confidence=False,
        instrument_hint=False,
        progressive=False,
    )
    license = "Apache-2.0"
    runtime = "torch"
    description = (
        "Dettato: multi-instrument transcription with drums and velocities (PyTorch)"
    )
    default_model = DETTATO_MODEL
    instruments = ()

    def __init__(self, model: str | None, options: dict):
        super().__init__(model, options)
        self._device: str | None = options.get("device")
        self._model = None

    def load(self) -> None:
        if self.model != DETTATO_MODEL:
            raise ValueError(
                f"the Dettato backend loads only {DETTATO_MODEL!r}, not "
                f"{self.model!r}; set the DETTATO_WEIGHTS environment variable "
                "to load its weights from disk"
            )
        import dettato

        device = _default_device(self._device)
        self._model = dettato.Dettato.from_pretrained(device)
        self.runtime = f"torch/{device}"

    def transcribe(
        self, path: str, options: TranscribeOptions, ctx: JobContext
    ) -> None:
        assert self._model is not None, "the model is not loaded"
        duration_s = _duration_s(path)
        ctx.started(duration_s)
        ctx.progress(0.0, duration_s)
        if ctx.cancel_event.is_set():
            return
        result = self._model.transcribe(path)
        if ctx.cancel_event.is_set():
            return
        tracks, notes = _from_result(result.tracks)
        t1 = max(duration_s or 0.0, notes[-1].onset) if notes else duration_s or 0.0
        ctx.tracks(tracks)
        ctx.notes(0.0, t1, notes)
        end = duration_s if duration_s is not None else t1
        ctx.progress(end, end)


# ---------------------------------------------------------------------------
# MuScriptor: instrument hints, notes chunk by chunk, no velocities (PyTorch)
# ---------------------------------------------------------------------------

MUSCRIPTOR_SIZES = ("small", "medium", "large")
#: Seconds of audio in each chunk MuScriptor transcribes. The package keeps
#: it private (``muscriptor.transcription_model._SEGMENT_DURATION``).
MUSCRIPTOR_CHUNK_S = 5.0
#: The Hugging Face page of each size, where its terms are accepted.
MUSCRIPTOR_MODEL_PAGE = "https://huggingface.co/MuScriptor/muscriptor-{size}"
#: MuScriptor's instrument classes, in the order of the package's
#: ``muscriptor.tokenizer.mt3.MT3_FULL_PLUS_GROUP_NAMES``: class name, track
#: name, General MIDI program (the first of the class's group) and is_drum.
#: A class's track id is its index here.
MUSCRIPTOR_CLASSES: tuple[tuple[str, str, int, bool], ...] = (
    ("acoustic_piano", "Acoustic Piano", 0, False),
    ("electric_piano", "Electric Piano", 2, False),
    ("chromatic_percussion", "Chromatic Percussion", 8, False),
    ("organ", "Organ", 16, False),
    ("acoustic_guitar", "Acoustic Guitar", 24, False),
    ("clean_electric_guitar", "Clean Electric Guitar", 26, False),
    ("distorted_electric_guitar", "Distorted Electric Guitar", 29, False),
    ("acoustic_bass", "Acoustic Bass", 32, False),
    ("electric_bass", "Electric Bass", 33, False),
    ("violin", "Violin", 40, False),
    ("viola", "Viola", 41, False),
    ("cello", "Cello", 42, False),
    ("contrabass", "Contrabass", 43, False),
    ("orchestral_harp", "Orchestral Harp", 46, False),
    ("timpani", "Timpani", 47, False),
    ("string_ensemble", "String Ensemble", 48, False),
    ("synth_strings", "Synth Strings", 50, False),
    ("voice", "Voice", 52, False),
    ("orchestra_hit", "Orchestra Hit", 55, False),
    ("trumpet", "Trumpet", 56, False),
    ("trombone", "Trombone", 57, False),
    ("tuba", "Tuba", 58, False),
    ("french_horn", "French Horn", 60, False),
    ("brass_section", "Brass Section", 61, False),
    ("soprano_and_alto_sax", "Soprano and Alto Sax", 64, False),
    ("tenor_sax", "Tenor Sax", 66, False),
    ("baritone_sax", "Baritone Sax", 67, False),
    ("oboe", "Oboe", 68, False),
    ("english_horn", "English Horn", 69, False),
    ("bassoon", "Bassoon", 70, False),
    ("clarinet", "Clarinet", 71, False),
    ("flutes", "Flutes", 72, False),
    ("synth_lead", "Synth Lead", 80, False),
    ("synth_pad", "Synth Pad", 88, False),
    ("drums", "Drums", 0, True),
)
_MUSCRIPTOR_IDS = {row[0]: i for i, row in enumerate(MUSCRIPTOR_CLASSES)}
#: ``huggingface_hub`` errors that mean the weights need a login, by class name.
_AUTH_ERRORS = ("GatedRepoError", "LocalTokenNotFoundError", "RepositoryNotFoundError")
_MPS_ADVICE = (
    "MuScriptor uses an operation PyTorch does not support on MPS; set "
    'backend_kwargs {"device": "cpu"} to run it on the CPU instead (slower)'
)


def _muscriptor_tracks(hint: list[str] | None) -> list[Track]:
    """One track per hinted class, in hint order; every class without a hint."""
    names = dict.fromkeys(hint) if hint else _MUSCRIPTOR_IDS
    tracks = []
    for name in names:
        if name not in _MUSCRIPTOR_IDS:
            raise ValueError(f"{name!r} is not a MuScriptor instrument")
        i = _MUSCRIPTOR_IDS[name]
        _, track_name, program, is_drum = MUSCRIPTOR_CLASSES[i]
        tracks.append(Track(i, track_name, program, is_drum))
    return tracks


def _muscriptor_note(event) -> Note:
    """The note a MuScriptor ``NoteEndEvent`` closes (it holds its start event),
    whose instrument must be in ``MUSCRIPTOR_CLASSES``."""
    start = event.start_event
    track = _MUSCRIPTOR_IDS[start.instrument]
    onset = float(start.start_time)
    return Note(
        onset=onset,
        offset=max(float(event.end_time), onset),
        pitch=int(round(start.pitch)),
        velocity=None,
        track=track,
        conf=None,
    )


def _is_auth_failure(exc: BaseException) -> bool:
    """Whether *exc*, or an error that led to it, is the Hub refusing the weights."""
    seen: set[int] = set()
    e: BaseException | None = exc
    while e is not None and id(e) not in seen:
        seen.add(id(e))
        if any(cls.__name__ in _AUTH_ERRORS for cls in type(e).__mro__):
            return True
        response = getattr(e, "response", None)
        if getattr(response, "status_code", None) in (401, 403):
            return True
        e = e.__cause__ or e.__context__
    return False


def _is_mps_unsupported(exc: BaseException) -> bool:
    """Whether *exc* is PyTorch's error for an operation MPS lacks."""
    return isinstance(exc, NotImplementedError) and "MPS" in str(exc)


def _capped(t: float, duration_s: float | None) -> float:
    return t if duration_s is None else min(t, duration_s)


class MuScriptorBackend(AMTBackend):
    """MuScriptor (https://pypi.org/project/muscriptor/), by Kyutai and Mirelo:
    35 instrument classes with drums, no velocities. A job may name the
    classes to expect, and its notes arrive chunk by chunk (about 5 s each).

    Options (``AMTConfig.backend_kwargs``):

    - ``device``: the PyTorch device (default MPS, then CUDA, then CPU).

    ``AMTConfig.model`` is the size: ``small``, ``medium`` (default) or
    ``large``. The weights download from the Hugging Face Hub on the first
    load, which needs a login; their licence is non-commercial. Notes for an
    instrument outside its 35 classes are dropped with a warning.
    """

    name = "muscriptor"
    capabilities = Capabilities(
        velocity=False,
        multitrack=True,
        drums=True,
        confidence=False,
        instrument_hint=True,
        progressive=True,
    )
    license = "MIT (code), CC BY-NC 4.0 (weights)"
    runtime = "torch"
    description = (
        "MuScriptor: multi-instrument transcription with instrument hints and "
        "notes every 5 s (PyTorch). The weights need a Hugging Face login "
        "(hf auth login, then accept the terms on the model page), and are for "
        "non-commercial use only, on audio you have the rights to."
    )
    default_model = "medium"
    instruments = tuple(row[0] for row in MUSCRIPTOR_CLASSES)

    @classmethod
    def check_model(cls, model: str | None) -> None:
        if model is not None and model not in MUSCRIPTOR_SIZES:
            raise ValueError(
                f"the MuScriptor backend's model is a size, one of "
                f"{', '.join(MUSCRIPTOR_SIZES)}; not {model!r}"
            )

    def __init__(self, model: str | None, options: dict):
        super().__init__(model, options)
        self._device: str | None = options.get("device")
        self._model = None

    def load(self) -> None:
        import muscriptor

        device = self._device or _default_device(None)
        try:
            self._model = muscriptor.TranscriptionModel.load_model(
                self.model, device=device
            )
        except Exception as exc:
            if _is_auth_failure(exc):
                page = MUSCRIPTOR_MODEL_PAGE.format(size=self.model)
                raise RuntimeError(
                    "the MuScriptor weights need a Hugging Face login and "
                    f"acceptance of their terms: run `hf auth login`, accept the "
                    f"terms on {page}, then start the server again"
                ) from exc
            if device.startswith("mps") and _is_mps_unsupported(exc):
                raise RuntimeError(_MPS_ADVICE) from exc
            raise
        self._device = device
        self.runtime = f"torch/{device}"

    def transcribe(
        self, path: str, options: TranscribeOptions, ctx: JobContext
    ) -> None:
        assert self._model is not None, "the model is not loaded"
        duration_s = _duration_s(path)
        ctx.started(duration_s)
        ctx.progress(0.0, duration_s)
        if ctx.cancel_event.is_set():
            return
        hint = options.instruments
        ctx.tracks(_muscriptor_tracks(hint))
        events = self._model.transcribe(path, instruments=list(hint) if hint else None)
        try:
            self._send_notes(events, duration_s, ctx)
        except NotImplementedError as exc:
            if str(self._device).startswith("mps") and _is_mps_unsupported(exc):
                raise RuntimeError(_MPS_ADVICE) from exc
            raise
        finally:
            close = getattr(events, "close", None)
            if close is not None:
                close()

    def _send_notes(self, events, duration_s: float | None, ctx: JobContext) -> None:
        """Send MuScriptor's *events* as one batch per chunk, with progress.

        MuScriptor yields a note's start and end as two events, then a
        ``ProgressEvent`` once a chunk is done. A note can sound into later
        chunks, so a chunk's batch ends at the first onset still sounding:
        the notes after it wait for the next batch, and no note is sent twice.
        Notes for a class outside ``MUSCRIPTOR_CLASSES`` are dropped with a
        warning.
        """
        sounding: dict[int, float] = {}  # start event index -> onset
        ended: list[Note] = []  # not sent yet
        dropped: dict[str, int] = {}  # unknown instrument -> notes dropped
        t0 = 0.0
        reached = 0.0
        for event in events:
            if ctx.cancel_event.is_set():
                return
            if hasattr(event, "completed"):  # ProgressEvent
                if event.completed == 0:
                    continue
                reached = _capped(event.completed * MUSCRIPTOR_CHUNK_S, duration_s)
                t1 = max(t0, min([reached, *sounding.values()]))
                batch = sorted(
                    (n for n in ended if n.onset <= t1), key=lambda n: n.onset
                )
                ended = [n for n in ended if n.onset > t1]
                if batch or t1 > t0:
                    ctx.notes(t0, t1, batch)
                    t0 = t1
                if ctx.cancel_event.is_set():
                    return
                ctx.progress(reached, duration_s)
            elif hasattr(event, "start_event"):  # NoteEndEvent
                sounding.pop(event.start_event.index, None)
                name = event.start_event.instrument
                if name in _MUSCRIPTOR_IDS:
                    ended.append(_muscriptor_note(event))
                else:
                    _warn_dropped(name, dropped)
                    dropped[name] += 1
            elif event.instrument in _MUSCRIPTOR_IDS:  # NoteStartEvent
                sounding[event.index] = float(event.start_time)
            else:
                _warn_dropped(event.instrument, dropped)
        # The last chunk's notes end after its ProgressEvent.
        t1 = max([t0, reached, *(n.onset for n in ended)])
        if ended or t1 > t0:
            if ctx.cancel_event.is_set():
                return
            ctx.notes(t0, t1, sorted(ended, key=lambda n: n.onset))
        if ctx.cancel_event.is_set():
            return
        end = duration_s if duration_s is not None else t1
        if dropped:
            log.warning(
                "MuScriptor dropped %d note(s) for instruments not in "
                "MUSCRIPTOR_CLASSES",
                sum(dropped.values()),
            )
        ctx.progress(end, end)


def _warn_dropped(name: str, dropped: dict[str, int]) -> None:
    """Warn the first time a job meets *name*, a class MuScriptor lacks."""
    if name not in dropped:
        dropped[name] = 0
        log.warning(
            "MuScriptor sent notes for %r, which is not in MUSCRIPTOR_CLASSES; "
            "dropping them",
            name,
        )


BACKENDS: dict[str, type[AMTBackend]] = {
    StubBackend.name: StubBackend,
    DettatoBackend.name: DettatoBackend,
    MuScriptorBackend.name: MuScriptorBackend,
}


def create_backend(name: str, model: str | None, options: dict) -> AMTBackend:
    """Build the backend called *name*; ``ValueError`` if there is none."""
    cls = BACKENDS.get(name)
    if cls is None:
        raise ValueError(
            f"unknown AMT backend {name!r}; known backends: {', '.join(BACKENDS)}"
        )
    return cls(model, dict(options))
