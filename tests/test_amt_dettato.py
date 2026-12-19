"""
© 2025–2026, Stefan Webb. Some Rights Reserved.

Except where otherwise noted, this work is licensed under a
Creative Commons Attribution-ShareAlike 4.0 International License
https://creativecommons.org/licenses/by-sa/4.0/deed.en

Tests for the Dettato AMT backend. The fast tests need neither Dettato nor
PyTorch; the model tests skip without them, or when the weights can't be
downloaded, and run a real AMT server on a generated recording.
"""

import os
import re
import sys
import threading
from types import SimpleNamespace

import pytest

from named_pipes.amt import AMTConfig, AMTServer
from named_pipes.amt.backends import (
    DettatoBackend,
    JobContext,
    Note,
    Track,
    TranscribeOptions,
    _from_result,
    create_backend,
    pick_device,
)
from named_pipes.tools.client import ToolClient

# ---------------------------------------------------------------------------
# Fast tests: no model
# ---------------------------------------------------------------------------


def test_pick_device_prefers_the_requested_device_then_mps_then_cuda_then_cpu():
    assert pick_device("cpu", True, True) == "cpu"
    assert pick_device("cuda:1", True, False) == "cuda:1"
    assert pick_device(None, True, True) == "mps"
    assert pick_device("", True, True) == "mps"
    assert pick_device(None, False, True) == "cuda"
    assert pick_device(None, False, False) == "cpu"


def test_the_amt_server_defaults_to_dettato():
    assert AMTConfig().backend == "dettato"
    loaded_before = "dettato" in sys.modules
    backend = create_backend("dettato", None, {})
    assert isinstance(backend, DettatoBackend)
    assert backend.model == "kobimusic/dettato"
    if not loaded_before:
        assert "dettato" not in sys.modules


def test_dettato_results_become_tracks_and_sorted_notes():
    tracks = [
        SimpleNamespace(
            name="Acoustic Grand Piano",
            program=0,
            is_drum=False,
            notes=[(1.0, 1.5, 60.4, 0.0), (0.0, 0.5, 64, 200.0)],
        ),
        SimpleNamespace(
            name="Drums", program=0, is_drum=True, notes=[(1.0, 0.9, 36, 99.6)]
        ),
    ]
    out_tracks, notes = _from_result(tracks)
    assert out_tracks == [
        Track(0, "Acoustic Grand Piano", 0, False),
        Track(1, "Drums", 0, True),
    ]
    assert notes == [
        Note(0.0, 0.5, 64, 127, 0, None),
        Note(1.0, 1.5, 60, 1, 0, None),
        Note(1.0, 1.0, 36, 100, 1, None),  # the inverted note ends at its onset
    ]
    assert all(type(n.onset) is float and type(n.pitch) is int for n in notes)

    assert _from_result([]) == ([Track(0, "Piano", 0, False)], [])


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


def test_a_dettato_job_calls_its_context_in_order(tmp_path):
    """The model's result goes to the context; the model itself is a fake."""
    piano = SimpleNamespace(
        name="Piano", program=0, is_drum=False, notes=[(5.0, 5.5, 60, 90)]
    )
    backend = DettatoBackend(None, {})
    results = [[piano], []]
    backend._model = SimpleNamespace(
        transcribe=lambda path: SimpleNamespace(tracks=results.pop(0))
    )
    unreadable = str(tmp_path / "song.m4a")  # soundfile can't read it
    open(unreadable, "wb").close()

    ctx = Recorder()
    backend.transcribe(unreadable, TranscribeOptions(), ctx)
    assert ctx.calls == [
        ("started", None),
        ("progress", 0.0, None),
        ("tracks", [Track(0, "Piano", 0, False)]),
        ("notes", 0.0, 5.0, [Note(5.0, 5.5, 60, 90, 0, None)]),
        ("progress", 5.0, 5.0),
    ]

    ctx = Recorder()  # a silent file: one empty track
    backend.transcribe(unreadable, TranscribeOptions(), ctx)
    assert ctx.calls[2:] == [
        ("tracks", [Track(0, "Piano", 0, False)]),
        ("notes", 0.0, 0.0, []),
        ("progress", 0.0, 0.0),
    ]


# ---------------------------------------------------------------------------
# Model tests: a real server on a generated recording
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

    def wait_for(self, event: str, job_id: str, timeout: float = 600) -> dict:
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


def _write_arpeggio(path: str) -> None:
    """About 4 s of piano-like tones, C4 E4 G4 C5, one after the other."""
    np = pytest.importorskip("numpy")
    sf = pytest.importorskip("soundfile")
    rate = 44100
    t = np.arange(rate) / rate
    tones = []
    for pitch in (60, 64, 67, 72):
        f0 = 440.0 * 2 ** ((pitch - 69) / 12)
        tone = sum(
            np.sin(2 * np.pi * f0 * k * t) / k**1.5
            for k in range(1, 6)
            if f0 * k < 15000
        )
        tones.append(0.3 * tone * np.exp(-3.0 * t))
    sf.write(path, np.concatenate(tones).astype(np.float32), rate)


@pytest.fixture(scope="module")
def dettato_server(tmp_path_factory):
    """A ready AMT server with the default (Dettato) backend, and a recording."""
    pytest.importorskip("dettato")
    pytest.importorskip("mido")
    try:
        DettatoBackend(None, {}).load()
    except Exception as exc:
        # No network, or the Hub refused the download. Behind a proxy that
        # refuses the host, the Hub client lets httpx's error through.
        if not isinstance(exc, OSError) and not type(exc).__module__.startswith(
            "httpx"
        ):
            raise
        pytest.skip(f"the Dettato weights could not be loaded: {exc!r}")
    folder = tmp_path_factory.mktemp("dettato")
    song = str(folder / "arpeggio.wav")
    _write_arpeggio(song)
    pipes = folder / "pipes"
    pipes.mkdir()
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("NAMED_PIPES_DIR", str(pipes))
        server = AMTServer(AMTConfig(name=f"t{os.getpid()}dettato", verbose=False))
        try:
            server.listen()
            assert server.wait_until_ready(600), server.load_error
            assert server.load_error is None, server.load_error
            yield server, song
        finally:
            server.close()


def test_dettato_transcribes_a_recording_to_midi_with_velocities(dettato_server):
    import mido

    server, song = dettato_server
    with ToolClient(server.name) as client:
        events = Events(client)
        queued = client.request("transcribe", path=song)
        assert queued["event"] == "job_queued", queued
        done = events.wait_for("job_done", queued["job_id"])
        rows = [
            row
            for m in events.of(queued["job_id"])
            if m["event"] == "notes"
            for row in m["rows"]
        ]
    assert rows
    assert all(row[3] is not None for row in rows)
    note_ons = [
        m
        for track in mido.MidiFile(done["files"]["midi"]).tracks
        for m in track
        if m.type == "note_on" and m.velocity > 0
    ]
    assert len(note_ons) >= 1


def test_list_components_describes_dettato(dettato_server):
    server, _ = dettato_server
    with ToolClient(server.name) as client:
        reply = client.request("list_components")
    dettato = reply["components"]["backend"]["dettato"]
    assert dettato["license"] == "Apache-2.0"
    assert re.fullmatch(r"torch/(mps|cuda|cpu)", dettato["runtime"])
    assert dettato["default_model"] == "kobimusic/dettato"
    caps = dettato["capabilities"]
    assert caps["velocity"] and caps["multitrack"] and caps["drums"]
    assert not caps["instrument_hint"] and not caps["progressive"]
    assert dettato["instruments"] is None


def test_an_instrument_hint_is_ignored_with_a_warning(dettato_server):
    server, song = dettato_server
    with ToolClient(server.name) as client:
        events = Events(client)
        queued = client.request("transcribe", path=song, instruments=["piano"])
        assert queued["event"] == "job_queued", queued
        assert len(queued["warnings"]) == 1
        assert "dettato" in queued["warnings"][0]
        events.wait_for("job_done", queued["job_id"])
