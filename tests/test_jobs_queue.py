"""
© 2025–2026, Stefan Webb. Some Rights Reserved.

Except where otherwise noted, this work is licensed under a
Creative Commons Attribution-ShareAlike 4.0 International License
https://creativecommons.org/licenses/by-sa/4.0/deed.en

Tests for the shared job queue (``named_pipes.tools.jobs``): jobs that outlive
their client, cancelling from any client, the finished jobs it remembers,
``list_jobs`` and ``get_job``. Real FIFOs, a tiny server whose jobs only wait
and write a file.
"""

import itertools
import logging
import os
import threading
import time
import uuid
from dataclasses import dataclass
from unittest.mock import patch

import pytest

from named_pipes.tools.client import ToolClient
from named_pipes.tools.jobs import MAX_FINISHED, Job, JobQueue
from named_pipes.tools.model_server import ModelWorker
from named_pipes.tools.server import ToolServer

_names = itertools.count()
KEYS = {
    "job_id",
    "pid",
    "path",
    "state",
    "position",
    "stage",
    "done_s",
    "total_s",
    "files",
    "result",
    "message",
}


@dataclass(eq=False)
class _WaitJob(Job):
    delay: float = 0.0
    fail: bool = False


class JobServer(ToolServer):
    """``run {path, delay, fail}``: a job that writes a file, waits *delay*
    seconds (stopping early when cancelled), then ends ``done``, or fails."""

    def __init__(
        self,
        name: str,
        out_dir: str,
        keep: int = MAX_FINISHED,
        max_active_per_pid: int | None = None,
    ):
        super().__init__(name, description="jobs", help_text="jobs")
        self.out_dir = out_dir
        self._worker = ModelWorker(
            f"{name}-worker", lambda: None, lambda: None, lambda exc: None
        )
        self.jobs = JobQueue(
            self, self._worker, keep, max_active_per_pid=max_active_per_pid
        )
        self.jobs.register()
        self.handler("run")(self._handle_run)
        self._worker.start()

    def _handle_run(self, msg: dict, pid: int | None) -> None:
        assert pid is not None
        job = _WaitJob(
            uuid.uuid4().hex,
            pid,
            msg.get("path", "/in.wav"),
            self.request_tag(msg),
            delay=float(msg.get("delay", 0.0)),
            fail=bool(msg.get("fail", False)),
        )
        position = self.jobs.add(job)
        if isinstance(position, str):
            self.reply(pid, "error", message=position, **self.request_tag(msg))
            return
        self.reply(pid, "job_queued", job_id=job.job_id, position=position, warnings=[])
        self.jobs.submit(job, self._run)

    def _run(self, job: Job) -> None:
        assert isinstance(job, _WaitJob)
        output = os.path.join(self.out_dir, f"{job.job_id}.out")
        job.outputs.append(output)
        with open(output, "w") as f:
            f.write("partial")
        self.jobs.send(job, "job_started", backend="wait", duration_s=job.delay)
        self.jobs.progress(job, "waiting", 0.0, job.delay)
        deadline = time.monotonic() + job.delay
        while time.monotonic() < deadline:
            if job.cancel_event.wait(0.01):
                return
        if job.fail:
            raise RuntimeError("the job broke")
        self.jobs.progress(job, "waiting", job.delay, job.delay)
        self.jobs.done(job, {"out": output}, {"waited": job.delay}, seconds=job.delay)

    def wait_idle(self, timeout: float) -> bool:
        return self._worker.wait_idle(timeout)

    def close(self):
        self.jobs.cancel_all()
        self._worker.stop()
        super().close()


@pytest.fixture
def jobs(tmp_path, monkeypatch):
    """``jobs(keep=..., max_active_per_pid=...)``: a listening JobServer
    writing to ``tmp_path/out``."""
    pipes = tmp_path / "pipes"
    pipes.mkdir()
    out = tmp_path / "out"
    out.mkdir()
    monkeypatch.setenv("NAMED_PIPES_DIR", str(pipes))
    servers: list[JobServer] = []

    def make(
        keep: int = MAX_FINISHED, max_active_per_pid: int | None = None
    ) -> JobServer:
        server = JobServer(
            f"t{os.getpid()}jobs{next(_names)}", str(out), keep, max_active_per_pid
        )
        servers.append(server)
        server.listen()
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

    def names(self, job_id: str) -> list[str]:
        with self._cond:
            return [
                m["event"]
                for m in self.items
                if m.get("job_id") == job_id and m["event"] not in ("job_queued", "job")
            ]


def client_as(name: str, pid: int) -> ToolClient:
    """A client that the server sees as process *pid*: a second client."""
    with patch("os.getpid", return_value=pid):
        return ToolClient(name)


def _run(client: ToolClient, **fields) -> dict:
    reply = client.request("run", **fields)
    assert reply is not None and reply["event"] == "job_queued"
    return reply


def _get(client: ToolClient, job_id) -> dict:
    reply = client.request("get_job", job_id=job_id)
    assert reply is not None
    return reply


def _warnings_about(caplog, pid: int) -> list[str]:
    return [
        r.getMessage()
        for r in caplog.records
        if r.levelno >= logging.WARNING and str(pid) in r.getMessage()
    ]


OTHER = os.getpid() + 100000


# ---------------------------------------------------------------------------
# Clients that leave
# ---------------------------------------------------------------------------


def test_a_running_job_outlives_its_client(jobs, caplog):
    server = jobs()
    with ToolClient(server.name) as watcher:
        with client_as(server.name, OTHER) as leaver:
            events = Events(leaver)
            job_id = _run(leaver, delay=0.3)["job_id"]
            events.wait_for("job_started", job_id)
        listed = watcher.request("list_jobs")["jobs"]
        assert [(j["job_id"], j["state"], j["pid"]) for j in listed] == [
            (job_id, "running", OTHER)
        ]
        assert server.wait_idle(5)
        job = _get(watcher, job_id)
    assert job["state"] == "done"
    assert os.path.isfile(job["files"]["out"])
    assert job["result"] == {"waited": 0.3}
    assert (job["stage"], job["done_s"], job["total_s"]) == ("waiting", 0.3, 0.3)
    assert "job_done" not in events.names(job_id)
    assert _warnings_about(caplog, OTHER) == []


def test_a_queued_job_outlives_its_client(jobs, caplog):
    server = jobs()
    with ToolClient(server.name) as watcher:
        with client_as(server.name, OTHER) as leaver:
            events = Events(leaver)
            first = _run(leaver, delay=0.2)["job_id"]
            second = _run(leaver, delay=0.1)["job_id"]
            events.wait_for("job_started", first)
        assert _get(watcher, second)["state"] == "queued"
        assert server.wait_idle(5)
        done = [_get(watcher, job_id) for job_id in (first, second)]
    for job in done:
        assert job["state"] == "done"
        assert os.path.isfile(job["files"]["out"])
    assert events.names(second) == []
    assert _warnings_about(caplog, OTHER) == []


def test_events_for_a_gone_client_are_dropped_quietly(jobs, caplog):
    caplog.set_level(logging.DEBUG)
    server = jobs()
    with client_as(server.name, OTHER) as leaver:
        job_id = _run(leaver, delay=0.2)["job_id"]
    with patch.object(server, "send_event", wraps=server.send_event) as send:
        start = time.monotonic()
        assert server.wait_idle(5)
    assert time.monotonic() - start < 2  # never waits on a write timeout
    assert [c for c in send.call_args_list if c.args[1:2] == (OTHER,)] == []
    assert server.jobs.snapshot(server.jobs._finished[job_id], None)["state"] == "done"
    assert _warnings_about(caplog, OTHER) == []


# ---------------------------------------------------------------------------
# Cancelling
# ---------------------------------------------------------------------------


def test_any_client_can_cancel_any_job(jobs):
    server = jobs()
    with ToolClient(server.name) as owner:
        events = Events(owner)
        queued = _run(owner, delay=5)
        job_id = queued["job_id"]
        events.wait_for("job_started", job_id)
        output = os.path.join(server.out_dir, f"{job_id}.out")
        assert os.path.isfile(output)
        with client_as(server.name, OTHER) as other:
            theirs = Events(other)
            reply = other.request("cancel", job_id=job_id)
            assert (reply["event"], reply["job_id"]) == ("cancelled", job_id)
            mine = events.wait_for("cancelled", job_id)
            assert mine["req_id"] == queued["req_id"]
            assert server.wait_idle(2)
            assert owner.request("ping")["event"] == "pong"  # all is in
            job = _get(other, job_id)
            again = other.request("cancel", job_id=job_id)
            assert theirs.names(job_id) == ["cancelled"]
    assert job["state"] == "cancelled"
    assert again["event"] == "error"
    assert events.names(job_id) == ["job_started", "progress", "cancelled"]
    assert not os.path.exists(output)


def test_the_submitter_cancelling_its_own_job_gets_one_cancelled(jobs):
    server = jobs()
    with ToolClient(server.name) as owner:
        events = Events(owner)
        first = _run(owner, delay=0.3)["job_id"]
        second = _run(owner)["job_id"]
        reply = owner.request("cancel", job_id=second)
        assert reply["event"] == "cancelled"
        assert server.wait_idle(5)
        assert owner.request("ping")["event"] == "pong"
        assert _get(owner, second)["state"] == "cancelled"
    assert events.names(second) == ["cancelled"]
    assert events.names(first)[-1] == "job_done"


def test_cancel_is_refused_for_unknown_and_finished_jobs(jobs):
    server = jobs()
    with ToolClient(server.name) as client:
        events = Events(client)
        done = _run(client)["job_id"]
        events.wait_for("job_done", done)
        for job_id in ("nope", done, None, 7):
            reply = client.request("cancel", job_id=job_id)
            assert reply["event"] == "error"
            assert reply["message"] == f"no queued or running job '{job_id}'"
        reply = client.request("cancel")
        assert reply["message"] == "no queued or running job 'None'"


def test_close_cancels_a_running_job(jobs):
    server = jobs()
    with ToolClient(server.name) as client:
        events = Events(client)
        job_id = _run(client, delay=30)["job_id"]
        events.wait_for("job_started", job_id)
    output = os.path.join(server.out_dir, f"{job_id}.out")
    assert os.path.isfile(output)
    start = time.monotonic()
    server.close()
    assert time.monotonic() - start < 2
    assert not os.path.exists(output)
    assert server.jobs._finished[job_id].state == "cancelled"


# ---------------------------------------------------------------------------
# get_job and list_jobs
# ---------------------------------------------------------------------------


def test_get_job_describes_a_failed_job_and_refuses_unknown_ones(jobs):
    server = jobs()
    with ToolClient(server.name) as client:
        events = Events(client)
        job_id = _run(client, fail=True)["job_id"]
        error = events.wait_for("error", job_id)
        failed = _get(client, job_id)
        unknown = _get(client, "nope")
        missing = client.request("get_job")
    assert error["message"] == "RuntimeError: the job broke"
    assert set(failed) - {"event", "req_id"} == KEYS
    assert failed["state"] == "failed"
    assert failed["message"] == error["message"]
    assert (failed["files"], failed["result"], failed["position"]) == (None,) * 3
    assert not os.path.exists(os.path.join(server.out_dir, f"{job_id}.out"))
    assert (unknown["event"], unknown["message"]) == ("error", "no job 'nope'")
    assert (missing["event"], missing["message"]) == ("error", "no job 'None'")


def test_only_the_last_finished_jobs_are_remembered(jobs):
    server = jobs(keep=2)
    with ToolClient(server.name) as client:
        events = Events(client)
        ids = [_run(client)["job_id"] for _ in range(3)]
        events.wait_for("job_done", ids[-1])
        assert server.wait_idle(5)
        first = _get(client, ids[0])
        listed = client.request("list_jobs")["jobs"]
    assert first["event"] == "error"
    assert [j["job_id"] for j in listed] == [ids[2], ids[1]]


def test_list_jobs_order_and_entries(jobs):
    server = jobs()
    with ToolClient(server.name) as client:
        events = Events(client)
        older = _run(client)["job_id"]
        events.wait_for("job_done", older)
        newer = _run(client, fail=True)["job_id"]
        events.wait_for("error", newer)
        running = _run(client, delay=5)["job_id"]
        queued = [_run(client)["job_id"] for _ in range(2)]
        events.wait_for("progress", running)
        listed = client.request("list_jobs")["jobs"]
        entries = {j["job_id"]: _get(client, j["job_id"]) for j in listed}
        assert client.request("cancel", job_id=running)["event"] == "cancelled"
    assert [(j["job_id"], j["state"], j["position"]) for j in listed] == [
        (running, "running", 0),
        (queued[0], "queued", 1),
        (queued[1], "queued", 2),
        (newer, "failed", None),
        (older, "done", None),
    ]
    for job in listed:
        assert set(job) == KEYS
        reply = entries[job["job_id"]]
        assert {k: v for k, v in reply.items() if k not in ("event", "req_id")} == job
    assert listed[0]["stage"] == "waiting"
    assert (listed[1]["stage"], listed[1]["done_s"], listed[1]["total_s"]) == (
        None,
        None,
        None,
    )
    assert listed[4]["files"] == {"out": os.path.join(server.out_dir, f"{older}.out")}
    assert listed[4]["result"] == {"waited": 0.0}
    assert listed[4]["message"] is None


def test_active_is_a_snapshot_of_queued_and_running_jobs(jobs):
    server = jobs()
    with ToolClient(server.name) as client:
        events = Events(client)
        finished = _run(client)["job_id"]
        events.wait_for("job_done", finished)
        running = _run(client, delay=5)["job_id"]
        queued = _run(client)["job_id"]
        events.wait_for("progress", running)
        active = server.jobs.active()
        assert [(j.job_id, j.state) for j in active] == [
            (running, "running"),
            (queued, "queued"),
        ]
        assert client.request("cancel", job_id=running)["event"] == "cancelled"
        assert [j.job_id for j in active] == [running, queued]  # not a live view
        events.wait_for("job_done", queued)
    assert server.jobs.active() == []


# ---------------------------------------------------------------------------
# The cap on active jobs per client
# ---------------------------------------------------------------------------


def _cap_message(n: int) -> str:
    return (
        f"this client already has {n} queued or running jobs (the limit is {n}); "
        "wait for one to finish or cancel one"
    )


def test_there_is_no_cap_by_default(jobs):
    server = jobs()
    assert server.jobs.max_active_per_pid is None
    with ToolClient(server.name) as client:
        ids = [_run(client, delay=5)["job_id"]]
        ids += [_run(client)["job_id"] for _ in range(4)]
        assert len(client.request("list_jobs")["jobs"]) == 5
        for job_id in ids:
            assert client.request("cancel", job_id=job_id)["event"] == "cancelled"


def test_a_client_at_the_cap_is_refused(jobs):
    server = jobs(max_active_per_pid=2)
    with ToolClient(server.name) as client:
        first = _run(client, delay=5)["job_id"]
        second = _run(client)["job_id"]
        reply = client.request("run")
        listed = client.request("list_jobs")["jobs"]
        for job_id in (first, second):
            client.request("cancel", job_id=job_id)
    assert reply["event"] == "error"
    assert reply["message"] == _cap_message(2)
    assert "job_id" not in reply
    assert [j["job_id"] for j in listed] == [first, second]


def test_another_client_is_not_held_back_by_the_cap(jobs):
    server = jobs(max_active_per_pid=1)
    with ToolClient(server.name) as client:
        mine = _run(client, delay=5)["job_id"]
        assert client.request("run")["event"] == "error"
        with client_as(server.name, OTHER) as other:
            theirs = _run(other)["job_id"]
        client.request("cancel", job_id=mine)
    assert theirs != mine


def test_a_finished_job_frees_a_slot(jobs):
    server = jobs(max_active_per_pid=1)
    with ToolClient(server.name) as client:
        events = Events(client)
        first = _run(client)["job_id"]
        events.wait_for("job_done", first)
        second = _run(client)["job_id"]
        events.wait_for("job_done", second)


def test_a_cancelled_job_frees_a_slot(jobs):
    server = jobs(max_active_per_pid=1)
    with ToolClient(server.name) as client:
        events = Events(client)
        first = _run(client, delay=5)["job_id"]
        refused = client.request("run")
        assert refused["event"] == "error"
        assert refused["message"] == _cap_message(1)
        assert client.request("cancel", job_id=first)["event"] == "cancelled"
        second = _run(client)["job_id"]
        events.wait_for("job_done", second)


def test_the_cap_is_checked_atomically_with_adding():
    queue = JobQueue(server=None, worker=None, max_active_per_pid=3)  # type: ignore[arg-type]
    barrier = threading.Barrier(20)
    results: list[int | str] = []
    checked: list[str] = []
    lock = threading.Lock()

    def check(active: list[Job]) -> None:
        checked.append("x")

    def add(i: int) -> None:
        job = Job(f"job{i}", 4242, "/in.wav")
        barrier.wait()
        result = queue.add(job, check)
        with lock:
            results.append(result)

    threads = [threading.Thread(target=add, args=(i,)) for i in range(20)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(5)
    assert sorted(r for r in results if isinstance(r, int)) == [0, 1, 2]
    assert [r for r in results if isinstance(r, str)] == [_cap_message(3)] * 17
    assert len(queue._active) == 3
    assert len(checked) == 3  # refused jobs never reach check


def test_a_cap_below_one_is_rejected():
    for bad in (0, -1):
        with pytest.raises(ValueError, match=str(bad)):
            JobQueue(server=None, worker=None, max_active_per_pid=bad)  # type: ignore[arg-type]
