"""
© 2025–2026, Stefan Webb. Some Rights Reserved.

Except where otherwise noted, this work is licensed under a
Creative Commons Attribution-ShareAlike 4.0 International License
https://creativecommons.org/licenses/by-sa/4.0/deed.en

`cpipe amt transcribe` waits for the job it starts and prints how it ended
(`job_done`, `error` or `cancelled`), not just `job_queued`, and exits
non-zero unless it ended with `job_done`. The job outlives cpipe:
`--no-wait` and Ctrl-C leave it running.

The tests run the real CLI against a real AMT server (stub backend) or a
scripted ToolServer, over real FIFOs.
"""

import itertools
import json
import os
import time

import pytest

from named_pipes.amt import AMTConfig, AMTServer
from named_pipes.amt.backends import (
    AMTBackend,
    Capabilities,
    JobContext,
    TranscribeOptions,
)
from named_pipes.app import cli
from named_pipes.interfaces.jobs import JOB_END_EVENTS, JOBS
from named_pipes.paths import job_output_dir
from named_pipes.registry import INTERFACES
from named_pipes.tools.client import ToolClient
from named_pipes.tools.server import ToolServer

mido = pytest.importorskip("mido")

_names = itertools.count()


class Failing(AMTBackend):
    """A backend whose every job fails."""

    name = "failing"
    capabilities = Capabilities()
    license = "none"
    runtime = "python"
    description = "fails"

    def __init__(self):
        super().__init__(None, {})

    def load(self) -> None:
        pass

    def transcribe(
        self, path: str, options: TranscribeOptions, ctx: JobContext
    ) -> None:
        raise RuntimeError("the model ran out of memory")


@pytest.fixture
def pipes(tmp_path, monkeypatch):
    path = tmp_path / "pipes"
    path.mkdir()
    monkeypatch.setenv("NAMED_PIPES_DIR", str(path))
    return path


@pytest.fixture
def song(tmp_path):
    path = tmp_path / "song.wav"
    path.write_bytes(b"RIFF")  # the stub never reads it
    return str(path)


@pytest.fixture
def amt(pipes):
    """``amt(**backend_kwargs)``: a listening AMT server with the stub backend."""
    servers: list[AMTServer] = []

    def make(backend: AMTBackend | None = None, **backend_kwargs) -> AMTServer:
        config = AMTConfig(
            name=f"t{os.getpid()}cjob{next(_names)}",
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


class ScriptedServer(ToolServer):
    """Answers transcribe with job A, then events of job B and a broadcast."""

    def __init__(self, name: str):
        super().__init__(name, description="stub", help_text="stub")

        @self.handler("transcribe")
        def _(msg, pid):
            self.send_event("job_queued", pid, job_id="A", position=0, warnings=[])
            self.send_event("job_done", pid, job_id="B", files={}, result={})
            self.send_event("error", pid, job_id="B", message="B failed")
            self.send_event("error", pid, message="not about A")
            self.send_event("state_changed", state="idle")
            self.send_event(
                "job_done",
                pid,
                job_id="A",
                files={"midi": "/a.mid"},
                result={"n_notes": 2},
            )


def transcribe(
    name: str, capsys, *argv, status: int = 0, **fields
) -> tuple[list[str], str]:
    """Run ``cpipe NAME transcribe -j FIELDS``: stdout lines and stderr.

    *status* is the exit status cpipe must end with.
    """
    try:
        cli.main([name, "transcribe", "-j", json.dumps(fields), *argv])
        code = 0
    except SystemExit as exc:
        code = exc.code
    assert code == status
    captured = capsys.readouterr()
    return captured.out.splitlines(), captured.err


def test_transcribe_waits_for_the_midi_file(amt, song, capsys):
    server = amt()
    out, _ = transcribe(server.name, capsys, path=song)
    assert len(out) == 1
    done = json.loads(out[0])
    assert set(done) == {"job_id", "files", "result", "seconds", "rtf"}
    assert os.path.isfile(done["files"]["midi"])
    assert len(mido.MidiFile(done["files"]["midi"]).tracks) > 0
    assert done["result"]["n_notes"] > 0
    assert isinstance(done["seconds"], float)
    assert done["rtf"] == pytest.approx(done["seconds"] / 4.0)


def test_a_job_that_fails_prints_its_error_and_exits_non_zero(amt, song, capsys):
    server = amt(backend=Failing())
    out, _ = transcribe(server.name, capsys, status=1, path=song)
    assert len(out) == 1
    error = json.loads(out[0])
    assert isinstance(error["job_id"], str)
    assert error["message"]
    folder = job_output_dir(server.name, error["job_id"])
    assert not os.path.isdir(folder) or not [
        f for f in os.listdir(folder) if f.endswith(".mid")
    ]


def test_a_refused_request_ends_at_once_and_exits_non_zero(amt, capsys):
    server = amt()
    start = time.monotonic()
    out, _ = transcribe(server.name, capsys, status=1, path="song.wav")
    assert time.monotonic() - start < 2
    assert len(out) == 1
    assert "absolute path" in out[0]


def test_events_of_another_job_do_not_end_the_wait(pipes, capsys):
    with ScriptedServer(f"t{os.getpid()}cjobs") as server:
        server.listen()
        out, _ = transcribe(server._tool_name, capsys, path="/x.wav")
    assert [json.loads(line) for line in out] == [
        {"job_id": "A", "files": {"midi": "/a.mid"}, "result": {"n_notes": 2}}
    ]


def test_a_cancelled_job_exits_non_zero_but_a_cancel_does_not(pipes, capsys):
    with ToolServer(f"t{os.getpid()}ccan", description="stub", help_text="stub") as s:

        @s.handler("transcribe")
        def _(msg, pid):
            s.send_event("job_queued", pid, job_id="A", position=0, warnings=[])
            s.send_event("cancelled", pid, job_id="A")

        @s.handler("cancel")
        def _(msg, pid):
            s.send_event("cancelled", pid, job_id=msg["job_id"])

        s.listen()
        # The job did not finish: no files to go on with.
        out, _ = transcribe(s._tool_name, capsys, status=1, path="/x.wav")
        assert out == ["A"]
        # The cancel command did what it was asked.
        cli.main([s._tool_name, "cancel", "-j", '{"job_id": "A"}'])
        assert capsys.readouterr().out.strip() == "A"


def test_the_timeout_bounds_only_the_wait_for_job_queued(amt, song, capsys):
    server = amt(step_delay_s=0.3)
    out, _ = transcribe(server.name, capsys, "--timeout", "0.5", path=song)
    assert len(out) == 1
    assert "midi" in json.loads(out[0])["files"]


def test_verbose_logs_job_events_without_note_rows(amt, song, capsys):
    server = amt()
    out, err = transcribe(server.name, capsys, "-v", path=song)
    assert len(out) == 1
    assert "midi" in json.loads(out[0])["files"]
    lines = err.splitlines()
    assert any(line.startswith("[cpipe] <- job_started ") for line in lines)
    notes = [line for line in lines if line.startswith("[cpipe] <- notes ")]
    assert notes
    assert not any("[[" in line for line in notes)
    assert "[[" not in err


def test_job_queued_warnings_go_to_stderr(amt, song, capsys):
    server = amt(capabilities={"instrument_hint": False})
    out, err = transcribe(server.name, capsys, path=song, instruments=["kazoo"])
    assert "cpipe: warning: " in err
    assert "instrument hint" in err
    assert "[cpipe]" not in err  # not verbose
    assert len(out) == 1
    assert "midi" in json.loads(out[0])["files"]


def test_no_wait_leaves_the_job_running(amt, song, tmp_path, capsys):
    server = amt(step_delay_s=0.2)
    out_dir = tmp_path / "midi"
    start = time.monotonic()
    out, _ = transcribe(
        server.name, capsys, "--no-wait", path=song, out_dir=str(out_dir)
    )
    assert time.monotonic() - start < 1
    assert out == []
    midi = out_dir / "song.mid"
    deadline = time.monotonic() + 5
    while not midi.is_file() and time.monotonic() < deadline:
        time.sleep(0.05)
    assert midi.is_file()


def test_ctrl_c_tells_how_to_cancel_the_job_it_leaves_running(
    amt, song, capsys, monkeypatch
):
    server = amt(step_delay_s=0.2)

    def interrupted(self, timeout):
        assert self.queued.wait(timeout)
        raise KeyboardInterrupt

    monkeypatch.setattr(cli._CpipeClient, "wait_for_job", interrupted)
    _, err = transcribe(server.name, capsys, status=130, path=song)
    job_ids = [line.split()[2] for line in err.splitlines() if "still running" in line]
    assert len(job_ids) == 1
    job_id = job_ids[0]
    cancel = json.dumps({"job_id": job_id})
    assert (
        f"cpipe: job {job_id} is still running; to stop it: "
        f"cpipe {server.name} cancel -j '{cancel}'"
    ) in err
    assert "cpipe: interrupted" in err
    assert server.wait_idle(5)
    with ToolClient(server.name) as client:
        job = client.request("get_job", job_id=job_id)
    assert job["state"] == "done"
    assert os.path.isfile(job["files"]["midi"])


def test_job_end_lookup():
    assert cli._job_end_events("transcribe") == set(JOB_END_EVENTS)
    assert cli._job_end_events("TRANSCRIBE") == set(JOB_END_EVENTS)
    assert set(JOB_END_EVENTS) == {"job_done", "error", "cancelled"}
    for cmd in ("ping", "greet", "chat_blocking"):
        assert cli._job_end_events(cmd) == frozenset()


def test_job_commands_end_with_events_of_the_jobs_interface():
    jobs = {event.name for event in JOBS.events}
    assert set(JOB_END_EVENTS) <= jobs
    assert "job_id" in {
        f.name for e in JOBS.events if e.name == "job_queued" for f in e.fields
    }
    found = False
    for interface in INTERFACES.values():
        events = {event.name for event in interface.events}
        for spec in interface.commands:
            if spec.reply == "job_queued":
                found = True
                assert cli._job_end_events(spec.name) == set(JOB_END_EVENTS), spec.name
            if spec.ends_with:
                assert set(spec.ends_with) <= events | jobs, spec.name
    assert found
