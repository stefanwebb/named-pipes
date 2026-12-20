"""
© 2025–2026, Stefan Webb. Some Rights Reserved.

Except where otherwise noted, this work is licensed under a
Creative Commons Attribution-ShareAlike 4.0 International License
https://creativecommons.org/licenses/by-sa/4.0/deed.en

Tests for the MuScriptor AMT backend. The fast tests put a fake ``muscriptor``
module in ``sys.modules``, whose model yields scripted events shaped like the
real package's; they need neither MuScriptor nor PyTorch. The model tests skip
without MuScriptor, or when its weights can't be downloaded.
"""

import itertools
import logging
import os
import sys
import threading
import types
from dataclasses import dataclass, fields
from types import SimpleNamespace

import pydantic
import pytest

from named_pipes.amt import AMTConfig, AMTServer
from named_pipes.amt.backends import (
    MUSCRIPTOR_CLASSES,
    JobContext,
    MuScriptorBackend,
    Note,
    Track,
    TranscribeOptions,
    create_backend,
)
from named_pipes.registry import Backend, ServerType, default_for, models_for_backend
from named_pipes.tools.client import ToolClient

_names = itertools.count()
DRUMS = len(MUSCRIPTOR_CLASSES) - 1  # the table's last class
assert MUSCRIPTOR_CLASSES[DRUMS][0] == "drums"


# ---------------------------------------------------------------------------
# A fake muscriptor package
# ---------------------------------------------------------------------------


@dataclass
class NoteStartEvent:
    pitch: int
    start_time: float
    index: int
    instrument: str


@dataclass
class NoteEndEvent:
    end_time: float
    start_event: NoteStartEvent


@dataclass
class ProgressEvent:
    completed: int
    total: int


def _script() -> list:
    """Three 5 s chunks of events, as MuScriptor yields them for 12 s of audio.

    A note sounds from the first chunk into the second, another from the last
    chunk past its ProgressEvent (MuScriptor closes it at the end).
    """
    s = [NoteStartEvent(p, t, i, c) for i, (p, t, c) in enumerate(_STARTS)]
    return [
        ProgressEvent(0, 3),
        s[0],
        NoteEndEvent(1.0, s[0]),
        s[1],
        NoteEndEvent(1.05, s[1]),
        s[2],
        ProgressEvent(1, 3),
        s[3],
        NoteEndEvent(6.5, s[3]),
        NoteEndEvent(7.0, s[2]),
        ProgressEvent(2, 3),
        s[4],
        ProgressEvent(3, 3),
        NoteEndEvent(11.01, s[4]),
    ]


_STARTS = [
    (60, 0.5, "acoustic_piano"),
    (36, 1.0, "drums"),
    (64.0, 4.0, "acoustic_piano"),
    (67, 6.0, "violin"),
    (72, 11.0, "acoustic_piano"),
]
#: The notes of :func:`_script`, by onset.
NOTES = [
    Note(0.5, 1.0, 60, None, 0, None),
    Note(1.0, 1.05, 36, None, DRUMS, None),
    Note(4.0, 7.0, 64, None, 0, None),
    Note(6.0, 6.5, 67, None, 9, None),
    Note(11.0, 11.01, 72, None, 0, None),
]
#: Where :func:`_script` sends the chunk after the n-th ProgressEvent.
AFTER_FIRST_CHUNK = 7


class FakeModel:
    """Yields its script for any file, and records what it was asked."""

    def __init__(self, script: list):
        self.script = script
        self.calls: list[tuple] = []
        self.yielded = 0
        self.closed = False

    def transcribe(self, audio, instruments=None):
        self.calls.append((audio, instruments))
        try:
            for event in self.script:
                self.yielded += 1
                if isinstance(event, Exception):
                    raise event
                yield event
        except GeneratorExit:
            self.closed = True
            raise


class FakeMuScriptor:
    """``muscriptor.TranscriptionModel``: ``load_model`` raises :attr:`error`
    if it is set, else returns :attr:`model`."""

    def __init__(self):
        self.model = FakeModel(_script())
        self.error: BaseException | None = None
        self.loads: list[tuple] = []

    def load_model(self, weights_path=None, device=None, dtype=None):
        self.loads.append((weights_path, device))
        if self.error is not None:
            raise self.error
        return self.model


@pytest.fixture
def fake_muscriptor(monkeypatch):
    fake = FakeMuScriptor()
    module = types.ModuleType("muscriptor")
    module.TranscriptionModel = fake  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "muscriptor", module)
    return fake


def _loaded(fake: FakeMuScriptor, device: str = "cpu") -> MuScriptorBackend:
    backend = MuScriptorBackend(None, {"device": device})
    backend.load()
    return backend


@pytest.fixture
def song(tmp_path):
    """12 s of silence."""
    np = pytest.importorskip("numpy")
    sf = pytest.importorskip("soundfile")
    path = str(tmp_path / "song.wav")
    sf.write(path, np.zeros(12 * 16000, dtype=np.float32), 16000)
    return path


class Recorder(JobContext):
    """Records a backend's calls to its job context."""

    def __init__(self):
        self.cancel_event = threading.Event()
        self.calls: list[tuple] = []

    def started(self, duration_s):
        self.calls.append(("started", duration_s))

    def progress(self, done_s, total_s):
        self.calls.append(("progress", done_s, total_s))

    def tracks(self, tracks):
        self.calls.append(("tracks", tracks))

    def notes(self, t0, t1, notes):
        self.calls.append(("notes", t0, t1, notes))


# ---------------------------------------------------------------------------
# Fast tests: a fake model
# ---------------------------------------------------------------------------


def test_constructing_the_backend_imports_nothing_heavy():
    loaded_before = {m for m in ("muscriptor", "torch") if m in sys.modules}
    backend = create_backend("muscriptor", None, {})
    assert isinstance(backend, MuScriptorBackend)
    assert backend.model == "medium"
    for module in ("muscriptor", "torch"):
        if module not in loaded_before:
            assert module not in sys.modules
    assert AMTConfig().backend == "dettato"


def test_load_passes_the_size_and_device(fake_muscriptor):
    backend = MuScriptorBackend("small", {"device": "cpu"})
    assert backend.runtime == "torch"
    backend.load()
    assert fake_muscriptor.loads == [("small", "cpu")]
    assert backend.runtime == "torch/cpu"


def test_a_job_sends_a_batch_per_chunk_with_progress_between(fake_muscriptor, song):
    backend = _loaded(fake_muscriptor)
    ctx = Recorder()
    backend.transcribe(song, TranscribeOptions(), ctx)
    all_tracks = [
        Track(i, name, program, is_drum)
        for i, (_, name, program, is_drum) in enumerate(MUSCRIPTOR_CLASSES)
    ]
    assert ctx.calls == [
        ("started", 12.0),
        ("progress", 0.0, 12.0),
        ("tracks", all_tracks),
        # The note from 4.0 s still sounds when the first chunk ends.
        ("notes", 0.0, 4.0, NOTES[:2]),
        ("progress", 5.0, 12.0),
        ("notes", 4.0, 10.0, NOTES[2:4]),
        ("progress", 10.0, 12.0),
        ("notes", 10.0, 11.0, []),
        ("progress", 12.0, 12.0),
        # The last chunk's note ends after its ProgressEvent.
        ("notes", 11.0, 12.0, NOTES[4:]),
        ("progress", 12.0, 12.0),
    ]
    sent = [n for call in ctx.calls if call[0] == "notes" for n in call[3]]
    assert all(n.velocity is None and n.conf is None for n in sent)
    assert all(type(n.onset) is float and type(n.pitch) is int for n in sent)
    assert fake_muscriptor.model.calls == [(song, None)]


def test_without_a_duration_the_job_ends_at_the_last_batch(fake_muscriptor, tmp_path):
    backend = _loaded(fake_muscriptor)
    unreadable = str(tmp_path / "song.m4a")  # soundfile can't read it
    open(unreadable, "wb").close()
    ctx = Recorder()
    backend.transcribe(unreadable, TranscribeOptions(), ctx)
    assert ctx.calls[:2] == [("started", None), ("progress", 0.0, None)]
    assert ctx.calls[-2:] == [
        ("notes", 11.0, 15.0, NOTES[4:]),
        ("progress", 15.0, 15.0),
    ]


def test_batches_tile_the_timeline_and_hold_every_onset(fake_muscriptor, song):
    backend = _loaded(fake_muscriptor)
    ctx = Recorder()
    backend.transcribe(song, TranscribeOptions(), ctx)
    batches = [call[1:] for call in ctx.calls if call[0] == "notes"]
    assert batches[0][0] == 0.0
    for (_, t1, _), (t0, _, _) in itertools.pairwise(batches):
        assert t0 == t1
    for t0, t1, notes in batches:
        assert t0 <= t1
        assert all(t0 <= n.onset <= t1 for n in notes)
    assert [n for _, _, notes in batches for n in notes] == NOTES


def test_the_hint_reaches_the_model_and_names_the_tracks(fake_muscriptor, song):
    fake_muscriptor.model.script = [
        e
        for e in _script()
        if not isinstance(e, NoteStartEvent | NoteEndEvent)
        or _start(e).instrument != "violin"
    ]
    backend = _loaded(fake_muscriptor)
    ctx = Recorder()
    hint = ["drums", "acoustic_piano", "drums"]
    backend.transcribe(song, TranscribeOptions(instruments=hint), ctx)
    assert fake_muscriptor.model.calls == [(song, hint)]
    tracks = next(call[1] for call in ctx.calls if call[0] == "tracks")
    assert tracks == [
        Track(DRUMS, "Drums", 0, True),
        Track(0, "Acoustic Piano", 0, False),
    ]
    assert sum(call[0] == "tracks" for call in ctx.calls) == 1


def _start(event) -> NoteStartEvent:
    return event if isinstance(event, NoteStartEvent) else event.start_event


def test_tracks_follow_the_table():
    backend = MuScriptorBackend(None, {})
    assert backend.instruments == tuple(row[0] for row in MUSCRIPTOR_CLASSES)
    assert len(set(backend.instruments)) == len(backend.instruments)
    for i, (name, track_name, program, is_drum) in enumerate(MUSCRIPTOR_CLASSES):
        assert 0 <= program <= 127
        assert is_drum == (name == "drums")
        assert track_name
    drums = MUSCRIPTOR_CLASSES[DRUMS]
    assert drums == ("drums", "Drums", 0, True)
    assert MUSCRIPTOR_CLASSES[backend.instruments.index("violin")][2] == 40


def _script_with_unknown_notes() -> list:
    """:func:`_script` with three notes for classes outside the table: one
    inside the first chunk, one sounding past it, and one ending after the
    last ProgressEvent, beyond 12 s."""
    a = NoteStartEvent(50, 2.0, 10, "program_100")
    b = NoteStartEvent(52, 3.5, 11, "program_100")
    c = NoteStartEvent(54, 10.5, 12, "program_101")
    script = _script()
    script.insert(script.index(ProgressEvent(1, 3)), a)
    script.insert(script.index(ProgressEvent(1, 3)), NoteEndEvent(3.0, a))
    script.insert(script.index(ProgressEvent(1, 3)), b)
    script.insert(script.index(ProgressEvent(2, 3)), NoteEndEvent(8.0, b))
    script.insert(script.index(ProgressEvent(3, 3)), c)
    script.append(NoteEndEvent(14.0, c))
    return script


def test_a_note_outside_the_table_is_dropped_and_the_job_finishes(
    fake_muscriptor, song
):
    backend = _loaded(fake_muscriptor)
    plain = Recorder()
    backend.transcribe(song, TranscribeOptions(), plain)
    fake_muscriptor.model.script = _script_with_unknown_notes()
    ctx = Recorder()
    backend.transcribe(song, TranscribeOptions(), ctx)
    assert ctx.calls == plain.calls
    assert ctx.calls[-1] == ("progress", 12.0, 12.0)
    sent = [n for call in ctx.calls if call[0] == "notes" for n in call[3]]
    assert sent == NOTES
    assert all(n.track in range(len(MUSCRIPTOR_CLASSES)) for n in sent)


def test_a_dropped_instrument_is_warned_about_once_per_job(
    fake_muscriptor, song, caplog
):
    fake_muscriptor.model.script = _script_with_unknown_notes()
    backend = _loaded(fake_muscriptor)

    def messages() -> list[str]:
        return [
            r.getMessage()
            for r in caplog.records
            if r.name == "named_pipes.amt.backends" and r.levelno == logging.WARNING
        ]

    with caplog.at_level(logging.WARNING, logger="named_pipes.amt.backends"):
        backend.transcribe(song, TranscribeOptions(), Recorder())
        first = messages()
        caplog.clear()
        backend.transcribe(song, TranscribeOptions(), Recorder())
        second = messages()
    assert len(first) == 3
    assert sum("'program_100'" in m for m in first) == 1
    assert sum("'program_101'" in m for m in first) == 1
    totals = [m for m in first if "program_" not in m]
    assert len(totals) == 1 and "3" in totals[0]
    assert sum("'program_100'" in m for m in second) == 1


class CancelAfterFirstBatch(Recorder):
    def notes(self, t0, t1, notes):
        super().notes(t0, t1, notes)
        self.cancel_event.set()


def test_a_cancel_between_chunks_stops_the_job(fake_muscriptor, song):
    backend = _loaded(fake_muscriptor)
    ctx = CancelAfterFirstBatch()
    backend.transcribe(song, TranscribeOptions(), ctx)
    assert [call[0] for call in ctx.calls] == [
        "started",
        "progress",
        "tracks",
        "notes",
    ]
    model = fake_muscriptor.model
    assert model.yielded == AFTER_FIRST_CHUNK
    assert model.closed


def test_a_cancel_from_the_model_stops_before_the_next_context_call(
    fake_muscriptor, song
):
    ctx = Recorder()
    script = _script()

    def cancelling():
        for i, event in enumerate(script):
            if i == AFTER_FIRST_CHUNK - 1:  # the first chunk's ProgressEvent
                ctx.cancel_event.set()
            yield event

    fake_muscriptor.model.transcribe = lambda audio, instruments=None: cancelling()
    _loaded(fake_muscriptor).transcribe(song, TranscribeOptions(), ctx)
    assert [call[0] for call in ctx.calls] == ["started", "progress", "tracks"]


class HTTPError(Exception):
    def __init__(self, status_code: int):
        super().__init__(f"{status_code} Client Error")
        self.response = SimpleNamespace(status_code=status_code)


class GatedRepoError(Exception):
    pass


@pytest.mark.parametrize(
    "error",
    [HTTPError(401), HTTPError(403), GatedRepoError("Access to model is restricted")],
)
def test_a_refused_download_says_how_to_log_in(fake_muscriptor, error):
    fake_muscriptor.error = error
    with pytest.raises(RuntimeError) as info:
        _loaded(fake_muscriptor)
    message = str(info.value)
    assert "hf auth login" in message
    assert "https://huggingface.co/MuScriptor/muscriptor-medium" in message
    assert info.value.__cause__ is error


def test_an_auth_error_is_found_in_the_cause_chain(fake_muscriptor):
    # The real package wraps the Hub's error in its own ModelDownloadError.
    error = RuntimeError("cannot download")
    error.__cause__ = GatedRepoError("gated")
    fake_muscriptor.error = error
    with pytest.raises(RuntimeError, match="hf auth login") as info:
        _loaded(fake_muscriptor)
    assert info.value.__cause__ is error


@pytest.mark.parametrize("error", [ConnectionError("offline"), HTTPError(500)])
def test_other_load_errors_pass_through(fake_muscriptor, error):
    fake_muscriptor.error = error
    with pytest.raises(type(error)) as info:
        _loaded(fake_muscriptor)
    assert info.value is error


MPS_ERROR = (
    "The operator 'aten::_fft_r2c' is not currently implemented for the MPS "
    "device. If you want this op to be added in priority during the prototype "
    "phase of this feature, please comment on "
    "https://github.com/pytorch/pytorch/issues/77764."
)


def test_an_mps_error_on_load_says_to_use_the_cpu(fake_muscriptor):
    error = NotImplementedError(MPS_ERROR)
    fake_muscriptor.error = error
    with pytest.raises(RuntimeError, match='"device": "cpu"') as info:
        _loaded(fake_muscriptor, device="mps")
    assert "MPS" in str(info.value)
    assert info.value.__cause__ is error

    with pytest.raises(NotImplementedError) as info:
        _loaded(fake_muscriptor, device="cpu")
    assert info.value is error


def test_an_mps_error_in_a_job_says_to_use_the_cpu(fake_muscriptor, song):
    error = NotImplementedError(MPS_ERROR)
    fake_muscriptor.model.script = [ProgressEvent(0, 3), error]
    backend = _loaded(fake_muscriptor, device="mps")
    with pytest.raises(RuntimeError, match='"device": "cpu"') as info:
        backend.transcribe(song, TranscribeOptions(), Recorder())
    assert info.value.__cause__ is error

    backend = _loaded(fake_muscriptor, device="cpu")
    with pytest.raises(NotImplementedError):
        backend.transcribe(song, TranscribeOptions(), Recorder())


@pytest.mark.parametrize("model", [None, "small", "medium", "large"])
def test_the_model_is_a_size(model):
    config = AMTConfig(backend="muscriptor", model=model)
    assert create_backend(config.backend, config.model, {}).model == (model or "medium")


def test_an_unknown_size_is_refused_by_the_config():
    with pytest.raises(pydantic.ValidationError) as info:
        AMTConfig(backend="muscriptor", model="huge")
    message = str(info.value)
    assert "'huge'" in message
    assert "small, medium, large" in message


@pytest.mark.parametrize("backend", ["stub", "dettato"])
def test_a_model_the_registry_does_not_list_needs_allow_unvetted(backend):
    with pytest.raises(pydantic.ValidationError) as info:
        AMTConfig(backend=backend, model="anything")
    assert "model registry" in str(info.value)
    assert "allow_unvetted" in str(info.value)
    AMTConfig(backend=backend, model="anything", allow_unvetted=True)


def test_the_registry_lists_three_sizes_and_keeps_dettato_the_default():
    rows = models_for_backend(ServerType.AMT, Backend.MUSCRIPTOR)
    assert [m.hub_id for m in rows] == [
        "MuScriptor/muscriptor-small",
        "MuScriptor/muscriptor-medium",
        "MuScriptor/muscriptor-large",
    ]
    assert [m.hub_id for m in rows if m.default] == ["MuScriptor/muscriptor-medium"]
    assert all("[MIT code, CC BY-NC 4.0 weights]" in m.description for m in rows)
    default = default_for(ServerType.AMT)
    assert default is not None and default.backends == [Backend.DETTATO]


# ---------------------------------------------------------------------------
# Server tests: real FIFOs
# ---------------------------------------------------------------------------


class Events:
    """Every event a client receives, but state changes."""

    def __init__(self, client: ToolClient):
        self.items: list[dict] = []
        self._cond = threading.Condition()
        client.on_any(self._on_event)

    def _on_event(self, msg: dict) -> None:
        if msg["event"] == "state_changed":
            return
        with self._cond:
            self.items.append(msg)
            self._cond.notify_all()

    def wait_for(self, event: str, job_id: str, timeout: float = 5) -> dict:
        def found():
            return next(
                (
                    m
                    for m in self.items
                    if m["event"] in (event, "error") and m.get("job_id") == job_id
                ),
                None,
            )

        with self._cond:
            assert self._cond.wait_for(found, timeout), f"no {event} for {job_id}"
            msg = found()
        assert msg["event"] == event, msg
        return msg

    def of(self, job_id: str) -> list[dict]:
        with self._cond:
            return [m for m in self.items if m.get("job_id") == job_id]


@pytest.fixture
def amt(tmp_path, monkeypatch):
    """``amt(backend, **backend_kwargs)``: a listening AMT server."""
    pipes = tmp_path / "pipes"
    pipes.mkdir()
    monkeypatch.setenv("NAMED_PIPES_DIR", str(pipes))
    servers: list[AMTServer] = []

    def make(backend: str, timeout: float = 5, **backend_kwargs) -> AMTServer:
        config = AMTConfig(
            name=f"t{os.getpid()}mus{next(_names)}",
            backend=backend,
            backend_kwargs=backend_kwargs,
            verbose=False,
        )
        server = AMTServer(config)
        servers.append(server)
        server.listen()
        assert server.wait_until_ready(timeout), server.load_error
        assert server.load_error is None, server.load_error
        return server

    yield make
    for server in servers:
        server.close()


def _check_progressive_job(events: Events, job_id: str) -> None:
    """At least two ``notes`` events before ``job_done``, with ``progress``
    between them, and no velocities."""
    names = [m["event"] for m in events.of(job_id)]
    assert names[-1] == "job_done", names
    first = names.index("notes")
    second = names.index("notes", first + 1)
    assert "progress" in names[first:second]
    rows = [
        row for m in events.of(job_id) if m["event"] == "notes" for row in m["rows"]
    ]
    assert rows
    assert all(row[3] is None for row in rows)


def test_a_job_over_the_pipes_sends_notes_as_it_goes(fake_muscriptor, amt, song):
    mido = pytest.importorskip("mido")
    server = amt("muscriptor", device="cpu")
    with ToolClient(server.name) as client:
        events = Events(client)
        queued = client.request("transcribe", path=song)
        assert queued["event"] == "job_queued", queued
        done = events.wait_for("job_done", queued["job_id"])
    _check_progressive_job(events, queued["job_id"])
    velocities = [
        m.velocity
        for track in mido.MidiFile(done["files"]["midi"]).tracks
        for m in track
        if m.type == "note_on" and m.velocity > 0
    ]
    assert len(velocities) == len(NOTES)
    assert set(velocities) == {80}


def test_a_job_with_a_dropped_note_is_transcribed_over_the_pipes(
    fake_muscriptor, amt, song
):
    mido = pytest.importorskip("mido")
    fake_muscriptor.model.script = _script_with_unknown_notes()
    server = amt("muscriptor", device="cpu")
    with ToolClient(server.name) as client:
        events = Events(client)
        queued = client.request("transcribe", path=song)
        assert queued["event"] == "job_queued", queued
        done = events.wait_for("job_done", queued["job_id"])
    notes = [
        m
        for track in mido.MidiFile(done["files"]["midi"]).tracks
        for m in track
        if m.type == "note_on" and m.velocity > 0
    ]
    assert len(notes) == len(NOTES)


def test_an_unknown_instrument_is_refused_with_the_valid_names(
    fake_muscriptor, amt, song
):
    server = amt("muscriptor", device="cpu")
    with ToolClient(server.name) as client:
        reply = client.request(
            "transcribe", path=song, instruments=["not_an_instrument"]
        )
    assert reply["event"] == "error", reply
    assert "not_an_instrument" in reply["message"]
    assert ", ".join(MuScriptorBackend.instruments) in reply["message"]
    assert fake_muscriptor.model.calls == []


def test_list_components_describes_muscriptor(amt):
    server = amt("stub")
    with ToolClient(server.name) as client:
        reply = client.request("list_components")
    muscriptor = reply["components"]["backend"]["muscriptor"]
    assert muscriptor["license"] == "MIT (code), CC BY-NC 4.0 (weights)"
    assert "hf auth login" in muscriptor["description"]
    assert "non-commercial" in muscriptor["description"]
    assert muscriptor["default_model"] == "medium"
    assert muscriptor["runtime"] == "torch"
    assert muscriptor["capabilities"] == {
        "velocity": False,
        "multitrack": True,
        "drums": True,
        "confidence": False,
        "instrument_hint": True,
        "progressive": True,
    }
    assert muscriptor["instruments"] == list(MuScriptorBackend.instruments)


# ---------------------------------------------------------------------------
# Model tests: the real package, and a real server on a generated recording
# ---------------------------------------------------------------------------


def test_the_table_matches_the_packages_classes():
    pytest.importorskip("muscriptor")
    from muscriptor.tokenizer.mt3 import (
        MT3_FULL_PLUS_GROUP_NAMES,
        get_group_program_map,
    )

    groups = get_group_program_map(
        "MT3_FULL_PLUS", misc_programs="SINGLETON_GROUPS", is_mt3=True
    )
    assert MuScriptorBackend.instruments == tuple(MT3_FULL_PLUS_GROUP_NAMES)
    for name, _, program, is_drum in MUSCRIPTOR_CLASSES:
        if not is_drum:
            assert program == groups[MT3_FULL_PLUS_GROUP_NAMES[name]][0], name


def test_the_fake_events_have_the_packages_fields():
    pytest.importorskip("muscriptor")

    from muscriptor import events

    for fake in (NoteStartEvent, NoteEndEvent, ProgressEvent):
        real = getattr(events, fake.__name__)
        assert [f.name for f in fields(real)] == [f.name for f in fields(fake)]


def _write_melody(path: str) -> None:
    """About 12 s of piano-like tones, a C major scale up and down."""
    np = pytest.importorskip("numpy")
    sf = pytest.importorskip("soundfile")
    rate = 44100
    t = np.arange(rate) / rate
    tones = []
    for pitch in (60, 62, 64, 65, 67, 69, 71, 72, 71, 69, 67, 65):
        f0 = 440.0 * 2 ** ((pitch - 69) / 12)
        tone = sum(
            np.sin(2 * np.pi * f0 * k * t) / k**1.5
            for k in range(1, 6)
            if f0 * k < 15000
        )
        tones.append(0.3 * tone * np.exp(-3.0 * t))
    sf.write(path, np.concatenate(tones).astype(np.float32), rate)


@pytest.fixture(scope="module")
def muscriptor_server(tmp_path_factory):
    """A ready AMT server with the MuScriptor backend, and a recording."""
    pytest.importorskip("muscriptor")
    pytest.importorskip("mido")
    try:
        MuScriptorBackend(None, {}).load()
    except Exception as exc:
        # Not logged in to the Hub, no network, or the Hub refused the
        # download. Behind a proxy that refuses the host, the Hub client lets
        # httpx's error through.
        refused = isinstance(exc, RuntimeError) and "hf auth login" in str(exc)
        if not (
            refused
            or isinstance(exc, OSError)
            or type(exc).__module__.startswith(("httpx", "huggingface_hub"))
        ):
            raise
        pytest.skip(f"the MuScriptor weights could not be loaded: {exc!r}")
    folder = tmp_path_factory.mktemp("muscriptor")
    song = str(folder / "scale.wav")
    _write_melody(song)
    pipes = folder / "pipes"
    pipes.mkdir()
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("NAMED_PIPES_DIR", str(pipes))
        config = AMTConfig(
            name=f"t{os.getpid()}muscriptor", backend="muscriptor", verbose=False
        )
        server = AMTServer(config)
        try:
            server.listen()
            assert server.wait_until_ready(600), server.load_error
            assert server.load_error is None, server.load_error
            yield server, song
        finally:
            server.close()


def test_muscriptor_sends_notes_during_a_long_job(muscriptor_server):
    server, song = muscriptor_server
    with ToolClient(server.name) as client:
        events = Events(client)
        queued = client.request("transcribe", path=song)
        assert queued["event"] == "job_queued", queued
        events.wait_for("job_done", queued["job_id"], timeout=600)
    _check_progressive_job(events, queued["job_id"])


def test_muscriptor_takes_an_instrument_hint(muscriptor_server):
    server, song = muscriptor_server
    with ToolClient(server.name) as client:
        events = Events(client)
        queued = client.request("transcribe", path=song, instruments=["acoustic_piano"])
        assert queued["event"] == "job_queued", queued
        events.wait_for("job_done", queued["job_id"], timeout=600)
    tracks = next(m for m in events.of(queued["job_id"]) if m["event"] == "tracks")
    assert tracks["tracks"] == [
        {"id": 0, "name": "Acoustic Piano", "program": 0, "is_drum": False}
    ]
