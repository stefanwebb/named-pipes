"""
© 2025–2026, Stefan Webb. Some Rights Reserved.

Except where otherwise noted, this work is licensed under a
Creative Commons Attribution-ShareAlike 4.0 International License
https://creativecommons.org/licenses/by-sa/4.0/deed.en

`cpipe amt transcribe` waits for the job it starts and prints how it ended,
not just `job_queued`: the server drops the jobs of a client that leaves.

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
from named_pipes.paths import amt_output_dir
from named_pipes.registry import INTERFACES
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
            self.send_event("transcribed", pid, job_id="B", midi="/b.mid", n_notes=1)
            self.send_event("error", pid, job_id="B", message="B failed")
            self.send_event("error", pid, message="not about A")
            self.send_event("state_changed", state="idle")
            self.send_event("transcribed", pid, job_id="A", midi="/a.mid", n_notes=2)


def transcribe(name: str, capsys, *argv, **fields) -> tuple[list[str], str]:
    """Run ``cpipe NAME transcribe -j FIELDS``: stdout lines and stderr."""
    cli.main([name, "transcribe", "-j", json.dumps(fields), *argv])
    captured = capsys.readouterr()
    return captured.out.splitlines(), captured.err


def test_transcribe_waits_for_the_midi_file(amt, song, capsys):
    server = amt()
    out, _ = transcribe(server.name, capsys, path=song)
    assert len(out) == 1
    done = json.loads(out[0])
    assert set(done) == {"job_id", "midi", "n_notes", "seconds", "rtf"}
    assert os.path.isfile(done["midi"])
    assert len(mido.MidiFile(done["midi"]).tracks) > 0


def test_a_job_that_fails_prints_its_error(amt, song, capsys):
    server = amt(backend=Failing())
    out, _ = transcribe(server.name, capsys, path=song)  # no SystemExit
    assert len(out) == 1
    error = json.loads(out[0])
    assert isinstance(error["job_id"], str)
    assert error["message"]
    folder = amt_output_dir(server.name, error["job_id"])
    assert not os.path.isdir(folder) or not [
        f for f in os.listdir(folder) if f.endswith(".mid")
    ]


def test_a_refused_request_ends_at_once(amt, capsys):
    server = amt()
    start = time.monotonic()
    out, _ = transcribe(server.name, capsys, path="song.wav")
    assert time.monotonic() - start < 2
    assert len(out) == 1
    assert "absolute path" in out[0]


def test_events_of_another_job_do_not_end_the_wait(pipes, capsys):
    with ScriptedServer(f"t{os.getpid()}cjobs") as server:
        server.listen()
        out, _ = transcribe(server._tool_name, capsys, path="/x.wav")
    assert [json.loads(line) for line in out] == [
        {"job_id": "A", "midi": "/a.mid", "n_notes": 2}
    ]


def test_the_timeout_bounds_only_the_wait_for_job_queued(amt, song, capsys):
    server = amt(step_delay_s=0.3)
    out, _ = transcribe(server.name, capsys, "--timeout", "0.5", path=song)
    assert len(out) == 1
    assert "midi" in json.loads(out[0])


def test_verbose_logs_job_events_without_note_rows(amt, song, capsys):
    server = amt()
    out, err = transcribe(server.name, capsys, "-v", path=song)
    assert len(out) == 1
    assert "midi" in json.loads(out[0])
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
    assert "midi" in json.loads(out[0])


def test_job_end_lookup():
    ends = {"transcribed", "error", "cancelled"}
    assert cli._job_end_events("transcribe") == ends
    assert cli._job_end_events("TRANSCRIBE") == ends
    for cmd in ("ping", "greet", "chat_blocking"):
        assert cli._job_end_events(cmd) == frozenset()


def test_declared_job_ends_are_events_of_the_interface():
    found = False
    for interface in INTERFACES.values():
        events = {event.name: event for event in interface.events}
        for spec in interface.commands:
            if not spec.ends_with:
                continue
            found = True
            assert set(spec.ends_with) <= set(events), spec.name
            assert spec.reply in events, spec.name
            assert "job_id" in {f.name for f in events[spec.reply].fields}
    assert found
