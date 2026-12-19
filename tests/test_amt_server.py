"""
© 2025–2026, Stefan Webb. Some Rights Reserved.

Except where otherwise noted, this work is licensed under a
Creative Commons Attribution-ShareAlike 4.0 International License
https://creativecommons.org/licenses/by-sa/4.0/deed.en

Tests for the AMT server: its job queue, the events a job sends, cancelling,
clients that leave, and the MIDI file it writes. Real FIFOs, stub backend.
"""

import itertools
import logging
import os
import sys
import threading
from unittest.mock import patch

import pydantic
import pytest

from named_pipes.amt import AMTConfig, AMTServer, AMTState
from named_pipes.amt.backends import (
    STUB_BATCHES,
    AMTBackend,
    Capabilities,
    JobContext,
    Note,
    Track,
    TranscribeOptions,
)
from named_pipes.app import cli
from named_pipes.paths import job_output_dir
from named_pipes.tools.client import ToolClient

mido = pytest.importorskip("mido")

_names = itertools.count()
COLUMNS = ["onset", "offset", "pitch", "velocity", "track", "conf"]
STUB_ROWS = [
    [[n.onset, n.offset, n.pitch, n.velocity, n.track, n.conf] for n in notes]
    for _, _, notes in STUB_BATCHES
]


class Scripted(AMTBackend):
    """A backend whose transcribe is the test's ``script(ctx)``."""

    name = "scripted"
    capabilities = Capabilities(velocity=True, multitrack=True, confidence=True)
    license = "none"
    runtime = "python"
    description = "scripted"

    def __init__(self, script=None):
        super().__init__(None, {})
        self.script = script

    def load(self) -> None:
        pass

    def transcribe(
        self, path: str, options: TranscribeOptions, ctx: JobContext
    ) -> None:
        if self.script is not None:
            self.script(ctx)
        else:
            ctx.tracks([Track(0, "Piano", 0, False)])
            ctx.notes(0.0, 1.0, [Note(0.0, 0.5, 60, 90, 0, 0.5)])


@pytest.fixture
def song(tmp_path):
    path = tmp_path / "song.wav"
    path.write_bytes(b"RIFF")  # the stub never reads it
    return str(path)


@pytest.fixture
def amt(tmp_path, monkeypatch):
    """``amt(**backend_kwargs)``: a listening AMT server with the stub backend."""
    pipes = tmp_path / "pipes"
    pipes.mkdir()
    monkeypatch.setenv("NAMED_PIPES_DIR", str(pipes))
    servers: list[AMTServer] = []

    def make(backend: AMTBackend | None = None, **backend_kwargs) -> AMTServer:
        config = AMTConfig(
            name=f"t{os.getpid()}amt{next(_names)}",
            backend="stub",
            backend_kwargs=backend_kwargs,
            verbose=False,
        )
        server = AMTServer(config, backend=backend)
        servers.append(server)
        server.listen()
        assert server.wait_until_ready(5)
        return server

    yield make
    for server in servers:
        server.close()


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
                    if m["event"] == event and m.get("job_id") == job_id
                ),
                None,
            )

        with self._cond:
            assert self._cond.wait_for(found, timeout), f"no {event} for {job_id}"
            return found()

    def of(self, job_id: str) -> list[dict]:
        with self._cond:
            return [m for m in self.items if m.get("job_id") == job_id]

    def names(self, job_id: str) -> list[str]:
        return [m["event"] for m in self.of(job_id) if m["event"] != "job_queued"]


def client_as(name: str, pid: int) -> ToolClient:
    """A client that the server sees as process *pid*: a second client."""
    with patch("os.getpid", return_value=pid):
        return ToolClient(name)


def _transcribe(client: ToolClient, **fields) -> dict:
    reply = client.request("transcribe", **fields)
    assert reply is not None
    return reply


def _note_ons(path: str) -> list[list]:
    """``[(channel, note, velocity), ...]`` per track of the MIDI file."""
    return [
        [(m.channel, m.note, m.velocity) for m in track if m.type == "note_on"]
        for track in mido.MidiFile(path).tracks
    ]


def _mid_files(folder: str) -> list[str]:
    if not os.path.isdir(folder):
        return []
    return [f for f in os.listdir(folder) if f.endswith(".mid")]


# ---------------------------------------------------------------------------
# A job from start to end
# ---------------------------------------------------------------------------


def test_a_job_sends_its_events_in_order_and_writes_the_midi_file(amt, song):
    server = amt()
    with ToolClient(server.name) as client:
        events = Events(client)
        queued = _transcribe(client, path=song)
        assert queued["event"] == "job_queued"
        assert queued["position"] == 0
        assert queued["warnings"] == []
        job_id = queued["job_id"]
        done = events.wait_for("job_done", job_id)

    assert events.names(job_id) == [
        "job_started",
        "progress",
        "tracks",
        "notes",
        "progress",
        "notes",
        "progress",
        "job_done",
    ]
    assert {m["req_id"] for m in events.of(job_id)} == {queued["req_id"]}
    started = events.wait_for("job_started", job_id)
    assert started["backend"] == "stub"
    assert started["duration_s"] == 4.0
    tracks = events.wait_for("tracks", job_id)["tracks"]
    assert tracks == [
        {"id": 0, "name": "Piano", "program": 0, "is_drum": False},
        {"id": 1, "name": "Drums", "program": 0, "is_drum": True},
    ]
    notes = [m for m in events.of(job_id) if m["event"] == "notes"]
    assert [m["columns"] for m in notes] == [COLUMNS, COLUMNS]
    assert [m["rows"] for m in notes] == STUB_ROWS
    assert [(m["t0"], m["t1"]) for m in notes] == [(0.0, 2.0), (2.0, 4.0)]
    progress = [m for m in events.of(job_id) if m["event"] == "progress"]
    assert [(m["done_s"], m["total_s"]) for m in progress] == [
        (0.0, 4.0),
        (2.0, 4.0),
        (4.0, 4.0),
    ]
    assert {m["stage"] for m in progress} == {"transcribing"}

    assert done["result"] == {"n_notes": sum(len(n) for _, _, n in STUB_BATCHES)}
    assert done["rtf"] == pytest.approx(done["seconds"] / 4.0)
    midi = done["files"]["midi"]
    assert set(done["files"]) == {"midi"}
    assert os.path.isfile(midi)
    assert os.path.dirname(midi) == job_output_dir(server.name, job_id)
    assert os.path.basename(midi) == "song.mid"
    piano, drums = _note_ons(midi)
    assert 9 not in {channel for channel, _, _ in piano}
    assert {channel for channel, _, _ in drums} == {9}
    assert [(n, v) for _, n, v in piano] == [(60, 90), (64, 80), (67, 85), (72, 70)]
    assert [(n, v) for _, n, v in drums] == [(36, 100), (38, 100)] * 2


def test_jobs_run_one_at_a_time_in_order(amt, song):
    server = amt(step_delay_s=0.2)
    with ToolClient(server.name) as client:
        events = Events(client)
        first = _transcribe(client, path=song)["job_id"]
        second = _transcribe(client, path=song)
        assert second["position"] == 1
        events.wait_for("tracks", first)
        jobs = client.request("list_jobs")["jobs"]
        assert [(j["job_id"], j["state"], j["position"]) for j in jobs] == [
            (first, "running", 0),
            (second["job_id"], "queued", 1),
        ]
        assert {j["pid"] for j in jobs} == {os.getpid()}
        assert {j["path"] for j in jobs} == {song}
        events.wait_for("job_done", second["job_id"])
        order = [(m["event"], m.get("job_id")) for m in events.items]
    assert order.index(("job_started", second["job_id"])) > order.index(
        ("job_done", first)
    )


def test_a_job_sent_while_the_model_loads_waits_for_it(tmp_path, monkeypatch, song):
    monkeypatch.setenv("NAMED_PIPES_DIR", str(tmp_path))
    gate = threading.Event()

    class SlowLoad(Scripted):
        def load(self):
            assert gate.wait(5)

    config = AMTConfig(name=f"t{os.getpid()}amtload", backend="stub", verbose=False)
    with AMTServer(config, backend=SlowLoad()) as server:
        server.listen()
        with ToolClient(server.name) as client:
            events = Events(client)
            assert client.request("get_state")["state"] == "loading"
            queued = _transcribe(client, path=song)
            assert queued["event"] == "job_queued"
            gate.set()
            events.wait_for("job_done", queued["job_id"])


# ---------------------------------------------------------------------------
# Cancelling
# ---------------------------------------------------------------------------


def test_a_queued_job_that_is_cancelled_never_starts(amt, song):
    server = amt(step_delay_s=0.2)
    with ToolClient(server.name) as client:
        events = Events(client)
        first = _transcribe(client, path=song)["job_id"]
        second = _transcribe(client, path=song)["job_id"]
        reply = client.request("cancel", job_id=second)
        assert reply["event"] == "cancelled"
        assert reply["job_id"] == second
        events.wait_for("job_done", first)
        assert server.wait_idle(5)
    assert events.names(second) == ["cancelled"]


def test_a_running_job_that_is_cancelled_sends_nothing_more(amt, song):
    server = amt(step_delay_s=0.5)
    with ToolClient(server.name) as client:
        events = Events(client)
        job_id = _transcribe(client, path=song)["job_id"]
        events.wait_for("tracks", job_id)
        assert client.request("cancel", job_id=job_id)["event"] == "cancelled"
        assert server.wait_idle(2)
        assert client.request("get_state")["state"] == "idle"
    assert events.names(job_id)[-1] == "cancelled"
    assert not {"job_done", "error", "notes"} & set(events.names(job_id))
    assert _mid_files(job_output_dir(server.name, job_id)) == []


def test_any_client_can_cancel_any_job(amt, song):
    server = amt(step_delay_s=0.5)
    with ToolClient(server.name) as owner:
        events = Events(owner)
        queued = _transcribe(owner, path=song)
        job_id = queued["job_id"]
        events.wait_for("tracks", job_id)
        with client_as(server.name, os.getpid() + 100000) as other:
            theirs = Events(other)
            reply = other.request("cancel", job_id=job_id)
            assert reply["event"] == "cancelled"
            assert reply["job_id"] == job_id
            mine = events.wait_for("cancelled", job_id)
            assert mine["req_id"] == queued["req_id"]
            assert server.wait_idle(2)
            # Round trips after the worker is idle: anything it sent is in.
            assert owner.request("ping")["event"] == "pong"
            job = other.request("get_job", job_id=job_id)
            again = other.request("cancel", job_id=job_id)
        assert job["state"] == "cancelled"
        assert again["event"] == "error"
        assert "no queued or running job" in again["message"]
    names = events.names(job_id)
    assert names[-1] == "cancelled"
    assert names.count("cancelled") == 1
    assert not {"job_done", "error"} & set(names)
    assert [m["event"] for m in theirs.of(job_id)] == ["cancelled", "job"]
    assert _mid_files(job_output_dir(server.name, job_id)) == []


def test_cancel_is_refused_for_jobs_that_are_not_there_or_finished(amt, song):
    server = amt()
    with ToolClient(server.name) as owner:
        events = Events(owner)
        done = _transcribe(owner, path=song)["job_id"]
        events.wait_for("job_done", done)
        for unknown in ("nope", done, None):
            reply = owner.request("cancel", job_id=unknown)
            assert reply["event"] == "error"
            assert reply["message"] == f"no queued or running job '{unknown}'"
        assert owner.request("get_job", job_id=done)["state"] == "done"


# ---------------------------------------------------------------------------
# Requests that are refused
# ---------------------------------------------------------------------------


def test_requests_that_cannot_be_served_are_refused(amt, song, tmp_path):
    server = amt()
    taken = tmp_path / "taken"
    taken.mkdir()
    (taken / "song.mid").write_bytes(b"mine")
    with ToolClient(server.name) as client:
        refusals = {
            "relative": {"path": "song.wav"},
            "missing": {"path": str(tmp_path / "missing.wav")},
            "folder": {"path": str(tmp_path)},
            "hint": {"path": song, "instruments": ["kazoo"]},
            "not a list": {"path": song, "instruments": "piano"},
            "out_dir": {"path": song, "out_dir": "relative"},
            "exists": {"path": song, "out_dir": str(taken)},
        }
        replies = {k: _transcribe(client, **v) for k, v in refusals.items()}
        assert client.request("list_jobs")["jobs"] == []
    for reply in replies.values():
        assert reply["event"] == "error"
        assert "job_id" not in reply
    assert "absolute" in replies["relative"]["message"]
    assert "kazoo" in replies["hint"]["message"]
    assert "piano" in replies["hint"]["message"]
    assert (taken / "song.mid").read_bytes() == b"mine"


def test_two_jobs_may_not_write_the_same_file(amt, song, tmp_path):
    server = amt(step_delay_s=0.2)
    with ToolClient(server.name) as client:
        events = Events(client)
        first = _transcribe(client, path=song, out_dir=str(tmp_path))
        assert first["event"] == "job_queued"
        second = _transcribe(client, path=song, out_dir=str(tmp_path))
        assert second["event"] == "error"
        events.wait_for("job_done", first["job_id"])


def test_a_transcribe_over_the_cap_is_refused(tmp_path, monkeypatch, song):
    monkeypatch.setenv("NAMED_PIPES_DIR", str(tmp_path))
    config = AMTConfig(
        name=f"t{os.getpid()}amtcap",
        backend="stub",
        backend_kwargs={"step_delay_s": 0.2},
        max_active_per_pid=1,
        verbose=False,
    )
    other_dir = tmp_path / "other"
    other_dir.mkdir()
    with AMTServer(config) as server:
        server.listen()
        assert server.wait_until_ready(5)
        with ToolClient(server.name) as client:
            events = Events(client)
            first = _transcribe(client, path=song)
            assert first["event"] == "job_queued"
            second = _transcribe(client, path=song, out_dir=str(other_dir))
            listed = client.request("list_jobs")["jobs"]
            events.wait_for("job_done", first["job_id"])
    assert second["event"] == "error"
    assert second["req_id"] is not None and second["req_id"] != first["req_id"]
    assert "job_id" not in second
    assert "the limit is 1" in second["message"]
    assert [j["job_id"] for j in listed] == [first["job_id"]]


def test_a_failed_load_stops_the_server_and_refuses_jobs(tmp_path, monkeypatch, song):
    monkeypatch.setenv("NAMED_PIPES_DIR", str(tmp_path))
    config = AMTConfig(
        name=f"t{os.getpid()}amtfail",
        backend="stub",
        backend_kwargs={"fail_load": "weights missing"},
        verbose=False,
    )
    with AMTServer(config) as server:
        stopped = server.listen()
        assert stopped.wait(5), "the server kept running without a model"
        assert "weights missing" in server.load_error
        assert server._state is AMTState.ERROR
        sent: list[tuple[str, int | None, dict]] = []
        server.send_event = lambda event, pid=None, **kw: sent.append((event, pid, kw))
        server._handle_transcribe({"path": song, "req_id": 7}, 4242)
    assert len(sent) == 1
    event, pid, fields = sent[0]
    assert (event, pid, fields["req_id"]) == ("error", 4242, 7)
    assert "weights missing" in fields["message"]
    assert "job_id" not in fields


def test_a_missing_mido_fails_the_load_with_the_install_hint(tmp_path, monkeypatch):
    monkeypatch.setenv("NAMED_PIPES_DIR", str(tmp_path))
    config = AMTConfig(name=f"t{os.getpid()}amtmido", backend="stub", verbose=False)
    with patch.dict(sys.modules, {"mido": None}), AMTServer(config) as server:
        assert server.listen().wait(5)
        assert 'pip install "named-pipes[amt]"' in server.load_error


def test_the_config_refuses_an_unknown_backend_and_a_relative_out_dir():
    with pytest.raises(pydantic.ValidationError):
        AMTConfig(backend="nope")
    with pytest.raises(pydantic.ValidationError):
        AMTConfig(out_dir="midi")


def test_the_config_refuses_a_cap_below_one():
    for bad in (0, -1):
        with pytest.raises(pydantic.ValidationError):
            AMTConfig(max_active_per_pid=bad)


# ---------------------------------------------------------------------------
# What a backend cannot give
# ---------------------------------------------------------------------------


def test_a_backend_without_velocity_sends_null_and_writes_80(amt, song):
    server = amt(capabilities={"velocity": False})
    with ToolClient(server.name) as client:
        events = Events(client)
        job_id = _transcribe(client, path=song)["job_id"]
        done = events.wait_for("job_done", job_id)
    rows = [r for m in events.of(job_id) if m["event"] == "notes" for r in m["rows"]]
    assert len(rows) == 8
    assert {row[3] for row in rows} == {None}
    velocities = {v for track in _note_ons(done["files"]["midi"]) for _, _, v in track}
    assert velocities == {80}


def test_a_hint_to_a_backend_that_takes_none_is_ignored_with_a_warning(amt, song):
    server = amt(capabilities={"instrument_hint": False})
    with ToolClient(server.name) as client:
        events = Events(client)
        queued = _transcribe(client, path=song, instruments=["kazoo"])
        assert queued["event"] == "job_queued"
        assert len(queued["warnings"]) == 1
        assert "instrument hint" in queued["warnings"][0]
        events.wait_for("job_done", queued["job_id"])


def test_a_big_batch_is_split_and_what_the_server_adds_is_sent(amt, song):
    notes = [Note(t / 100, t / 100 + 0.05, 60, 90, 0, None) for t in range(2500)]
    notes.reverse()

    def script(ctx):
        ctx.tracks([Track(0, "Piano", 0, False)])
        ctx.notes(0.0, 30.0, notes)

    server = amt(backend=Scripted(script))
    with ToolClient(server.name) as client:
        events = Events(client)
        job_id = _transcribe(client, path=song)["job_id"]
        done = events.wait_for("job_done", job_id)
    names = events.names(job_id)
    assert names == ["job_started", "progress", "tracks"] + ["notes"] * 3 + [
        "progress",
        "job_done",
    ]
    assert events.wait_for("job_started", job_id)["duration_s"] is None
    assert done["rtf"] is None and done["result"]["n_notes"] == 2500
    sliced = [m for m in events.of(job_id) if m["event"] == "notes"]
    assert [len(m["rows"]) for m in sliced] == [1000, 1000, 500]
    assert [(m["t0"], m["t1"]) for m in sliced] == [
        (0.0, 10.0),
        (10.0, 20.0),
        (20.0, 30.0),
    ]
    for m in sliced:
        assert all(m["t0"] <= row[0] <= m["t1"] for row in m["rows"])
    onsets = [row[0] for m in sliced for row in m["rows"]]
    assert onsets == sorted(onsets)
    progress = [m for m in events.of(job_id) if m["event"] == "progress"]
    assert progress[-1]["done_s"] == progress[-1]["total_s"]


@pytest.mark.parametrize(
    "script",
    [
        lambda ctx: ctx.notes(0.0, 1.0, []),  # before tracks
        lambda ctx: (ctx.tracks([]),),
        lambda ctx: (
            ctx.tracks([Track(0, "P", 0, False)]),
            ctx.notes(0.0, 1.0, [Note(0.0, 0.5, 128, 90, 0, None)]),
        ),
        lambda ctx: (
            ctx.tracks([Track(0, "P", 0, False)]),
            ctx.notes(0.0, 1.0, [Note(2.0, 2.5, 60, 90, 0, None)]),
        ),
        lambda ctx: (
            ctx.tracks([Track(0, "P", 0, False)]),
            ctx.notes(0.0, 1.0, [Note(0.0, 0.5, 60, 90, 7, None)]),
        ),
        lambda ctx: (
            ctx.tracks([Track(0, "P", 0, False)]),
            ctx.notes(0.0, 2.0, []),
            ctx.notes(1.0, 3.0, []),
        ),
        lambda ctx: 1 / 0,
    ],
)
def test_a_backend_that_sends_what_cannot_be_used_fails_the_job(amt, song, script):
    server = amt(backend=Scripted(script))
    with ToolClient(server.name) as client:
        events = Events(client)
        job_id = _transcribe(client, path=song)["job_id"]
        error = events.wait_for("error", job_id)
        assert "job_done" not in events.names(job_id)
        # The next job runs as usual.
        server.backend.script = None
        events.wait_for("job_done", _transcribe(client, path=song)["job_id"])
    assert error["message"]
    assert _mid_files(job_output_dir(server.name, job_id)) == []


# ---------------------------------------------------------------------------
# Clients that leave
# ---------------------------------------------------------------------------


def _warnings_about(caplog, pid: int) -> list[str]:
    return [
        r.getMessage()
        for r in caplog.records
        if r.levelno >= logging.WARNING and str(pid) in r.getMessage()
    ]


def test_a_running_job_outlives_its_client(amt, song, caplog):
    server = amt(step_delay_s=0.3)
    pid = os.getpid() + 100000
    with ToolClient(server.name) as watcher:
        with client_as(server.name, pid) as leaver:
            events = Events(leaver)
            job_id = _transcribe(leaver, path=song)["job_id"]
            events.wait_for("job_started", job_id)
        jobs = watcher.request("list_jobs")["jobs"]
        assert [(j["job_id"], j["state"], j["pid"]) for j in jobs] == [
            (job_id, "running", pid)
        ]
        assert server.wait_idle(5)
        job = watcher.request("get_job", job_id=job_id)
    assert job["state"] == "done"
    assert os.path.isfile(job["files"]["midi"])
    assert job["result"]["n_notes"] == sum(len(n) for _, _, n in STUB_BATCHES)
    assert "job_done" not in events.names(job_id)
    assert _warnings_about(caplog, pid) == []


def test_a_queued_job_outlives_its_client(amt, song, caplog):
    server = amt(step_delay_s=0.2)
    pid = os.getpid() + 100000
    with ToolClient(server.name) as watcher:
        with client_as(server.name, pid) as leaver:
            events = Events(leaver)
            first = _transcribe(leaver, path=song)["job_id"]
            second = _transcribe(leaver, path=song)["job_id"]
            events.wait_for("job_started", first)
        listed = watcher.request("list_jobs")["jobs"]
        assert [(j["job_id"], j["state"]) for j in listed] == [
            (first, "running"),
            (second, "queued"),
        ]
        assert server.wait_idle(5)
        jobs = [watcher.request("get_job", job_id=i) for i in (first, second)]
    for job in jobs:
        assert job["state"] == "done"
        assert os.path.isfile(job["files"]["midi"])
    assert events.names(second) == []
    assert _warnings_about(caplog, pid) == []


# ---------------------------------------------------------------------------
# Components, config and the command line
# ---------------------------------------------------------------------------


def test_list_components_describes_the_stub(amt):
    server = amt(capabilities={"velocity": False})  # the class is described
    with ToolClient(server.name) as client:
        reply = client.request("list_components")
    stub = reply["components"]["backend"]["stub"]
    assert set(stub["capabilities"]) == {
        "velocity",
        "multitrack",
        "drums",
        "confidence",
        "instrument_hint",
        "progressive",
    }
    assert all(stub["capabilities"].values())
    assert stub["license"] == "Apache-2.0"
    assert stub["runtime"] == "python"
    assert stub["default_model"] is None
    assert stub["instruments"] == ["piano", "bass", "guitar", "drums", "vocals"]


def test_list_components_reports_the_loaded_backends_runtime(amt):
    server = amt()
    server.backend.runtime = "python/test"
    with ToolClient(server.name) as client:
        reply = client.request("list_components")
    backends = reply["components"]["backend"]
    assert backends["stub"]["runtime"] == "python/test"
    assert backends["dettato"]["runtime"] == "torch"


def test_get_config_and_interfaces(amt):
    server = amt(step_delay_s=0.0)
    with ToolClient(server.name) as client:
        config = client.request("get_config")
        interfaces = client.request("list_interfaces")["interfaces"]
    assert config["backend"] == "stub"
    assert config["backend_kwargs"] == {"step_delay_s": 0.0}
    assert config["out_dir"] is None
    assert config["max_active_per_pid"] is None
    assert {"jobs", "amt"} <= set(interfaces)


def test_cpipe_builds_the_amt_server(tmp_path, monkeypatch):
    monkeypatch.setenv("NAMED_PIPES_DIR", str(tmp_path))
    server = cli._make_server(
        "amt",
        verbose=False,
        align=False,
        tts_model=None,
        tts_voice=None,
        isolate=False,
        no_speakers=False,
        stt_overrides=None,
        chat_overrides=None,
        amt_backend="stub",
    )
    try:
        assert isinstance(server, AMTServer)
        assert server.backend.name == "stub"
    finally:
        server.close()


def test_cpipe_help_lists_the_amt_server():
    text = cli.build_parser().format_help()
    assert "stt, amt, or stt-batch" in " ".join(text.split())  # help lines wrap
    assert "--amt-backend" in text
    assert "cpipe --serve amt" in text
    assert 'cpipe amt transcribe -j \'{"path": "/abs/song.wav"}\'' in text
