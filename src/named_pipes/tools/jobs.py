"""
© 2025–2026, Stefan Webb. Some Rights Reserved.

Except where otherwise noted, this work is licensed under a
Creative Commons Attribution-ShareAlike 4.0 International License
https://creativecommons.org/licenses/by-sa/4.0/deed.en

JobQueue — the job queue a ToolServer shares with any other job server.

A job server answers a job-starting command at once with ``job_queued`` and
runs the job later, on its ``ModelWorker`` thread, one job at a time. This
module holds what every such server does the same way (the ``jobs``
interface): the queued and running jobs, each job's events, ``cancel``,
``list_jobs``, ``get_job``, the finished jobs it remembers, and removing the
files of a job that failed or was cancelled.

A job outlives the client that sent it: events for a client that has gone
are skipped, and the job runs on. Only ``cancel``, from any client, or
stopping the server ends a job early.
"""

import logging
import os
import threading
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass, field

from named_pipes.tools.model_server import ModelWorker
from named_pipes.tools.server import ToolServer

log = logging.getLogger(__name__)

__all__ = ["MAX_FINISHED", "Job", "JobFailed", "JobQueue"]

#: Finished jobs remembered for ``list_jobs`` and ``get_job``; older ones are
#: forgotten.
MAX_FINISHED = 100
#: The states a job never leaves.
FINISHED_STATES = frozenset({"done", "failed", "cancelled"})


class JobFailed(Exception):
    """A job failed; the message, as it is, says why."""


@dataclass(eq=False)
class Job:
    """One job: who sent it, where it is, and what it has made so far."""

    job_id: str
    #: The client that sent it: the only one its events go to.
    pid: int
    #: The input path.
    path: str
    #: The fields that mark its events as answers to the request (``req_id``).
    tag: dict = field(default_factory=dict)
    #: queued, running, done, failed or cancelled.
    state: str = "queued"
    #: From the latest ``progress``.
    stage: str | None = None
    done_s: float | None = None
    total_s: float | None = None
    #: Set when the job is done.
    files: dict | None = None
    result: dict | None = None
    #: Set when the job has failed.
    message: str | None = None
    #: Files the job has created: removed if it fails or is cancelled.
    outputs: list[str] = field(default_factory=list)
    #: Held while sending the job's events and while cancelling it.
    lock: threading.Lock = field(default_factory=threading.Lock)
    cancel_event: threading.Event = field(default_factory=threading.Event)
    cancelled: bool = False

    @property
    def finished(self) -> bool:
        return self.state in FINISHED_STATES


class JobQueue:
    """The jobs of *server*, run in order on *worker*.

    Locking: :attr:`_lock` guards the active and finished collections. A
    job's lock may be held while taking the queue lock, never the other way
    round, so that a job's last event and its move to the finished jobs
    happen together.

    *max_active_per_pid*, when set, caps how many queued and running jobs one
    client pid may have; :meth:`add` refuses a job over it. The pid is what
    the client claims, so this stops a careless client, not a hostile one.
    """

    def __init__(
        self,
        server: ToolServer,
        worker: ModelWorker,
        keep: int = MAX_FINISHED,
        max_active_per_pid: int | None = None,
    ):
        if max_active_per_pid is not None and max_active_per_pid < 1:
            raise ValueError(
                f"max_active_per_pid must be at least 1, not {max_active_per_pid!r}"
            )
        self._server = server
        self._worker = worker
        #: How many queued and running jobs one pid may have; None: no limit.
        self.max_active_per_pid = max_active_per_pid
        #: How many finished jobs are remembered.
        self.keep = keep
        self._lock = threading.Lock()
        #: Queued and running jobs, oldest first: a job's position is its index.
        self._active: OrderedDict[str, Job] = OrderedDict()
        #: Finished jobs, oldest first.
        self._finished: OrderedDict[str, Job] = OrderedDict()

    def register(self) -> None:
        """Add the ``cancel``, ``list_jobs`` and ``get_job`` handlers."""
        self._server.handler("cancel")(self._handle_cancel)
        self._server.handler("list_jobs")(self._handle_list_jobs)
        self._server.handler("get_job")(self._handle_get_job)

    # -----------------------------------------------------------------------
    # Queueing (listener thread)
    # -----------------------------------------------------------------------

    def add(
        self, job: Job, check: Callable[[list[Job]], str | None] | None = None
    ) -> int | str:
        """Queue *job*; its position, or the message *check* refused it with.

        A job whose client already has :attr:`max_active_per_pid` queued or
        running jobs is refused with a message, before *check* runs. *check*
        is given the queued and running jobs, and runs atomically with adding
        the job.
        """
        with self._lock:
            n = self.max_active_per_pid
            if n is not None:
                active = sum(1 for j in self._active.values() if j.pid == job.pid)
                if active >= n:
                    return (
                        f"this client already has {n} queued or running jobs "
                        f"(the limit is {n}); wait for one to finish or cancel one"
                    )
            if check is not None:
                refusal = check(list(self._active.values()))
                if refusal is not None:
                    return refusal
            self._active[job.job_id] = job
            return len(self._active) - 1

    def active(self) -> list[Job]:
        """The queued and running jobs, oldest first: a snapshot."""
        with self._lock:
            return list(self._active.values())

    def submit(self, job: Job, run: Callable[[Job], None]) -> None:
        """Run ``run(job)`` on the worker, after the jobs already queued.

        *run* ends the job with :meth:`done`; an exception it raises fails
        the job.
        """
        self._worker.submit(lambda: self._run(job, run))

    def _run(self, job: Job, run: Callable[[Job], None]) -> None:
        with job.lock:
            if job.finished:
                return  # cancelled before it started
            with self._lock:
                job.state = "running"
        try:
            run(job)
        except Exception as exc:
            log.exception("%s: job %s failed", self._server.name, job.job_id)
            message = (
                str(exc)
                if isinstance(exc, JobFailed)
                else f"{type(exc).__name__}: {exc}"
            )
            self.fail(job, message)
        finally:
            if not job.finished:
                self.fail(job, "the job ended without a result")
            if job.state != "done":
                self._remove_outputs(job)

    # -----------------------------------------------------------------------
    # A job's events (worker thread)
    # -----------------------------------------------------------------------

    def send(self, job: Job, event: str, **fields) -> bool:
        """Send *event* about *job* to its client; False once the job is over.

        Nothing is sent after the job's last event or once it is cancelled.
        A client that has gone is skipped quietly, and the job runs on.
        """
        with job.lock:
            if job.cancelled or job.finished:
                return False
            self._write(job, event, fields)
            return True

    def progress(
        self, job: Job, stage: str, done_s: float, total_s: float | None
    ) -> bool:
        """Record how far *job* has got, then send ``progress``."""
        with self._lock:
            job.stage, job.done_s, job.total_s = stage, done_s, total_s
        return self.send(job, "progress", stage=stage, done_s=done_s, total_s=total_s)

    def done(self, job: Job, files: dict, result: dict, **fields) -> bool:
        """End *job* with ``job_done``; False if it had already ended.

        The job is retired before the event is sent, so a client that hears
        ``job_done`` finds the job's slot free.
        """
        with job.lock:
            if job.cancelled or job.finished:
                return False
            with self._lock:
                job.files, job.result = files, result
                self._retire(job, "done")
            self._write(job, "job_done", {"files": files, "result": result, **fields})
            return True

    def fail(self, job: Job, message: str) -> bool:
        """End *job* with ``error``; False if it had already ended.

        Retired before the event is sent, as in :meth:`done`.
        """
        with job.lock:
            if job.cancelled or job.finished:
                return False
            with self._lock:
                job.message = message
                self._retire(job, "failed")
            self._write(job, "error", {"message": message})
            return True

    def _write(self, job: Job, event: str, fields: dict) -> None:
        """Send *event* to the job's client, unless it has gone.

        Checked first, so the worker never waits on a pipe nobody reads.
        """
        if self._server.has_subscriber(job.pid):
            self._server.send_event(
                event, job.pid, job_id=job.job_id, **fields, **job.tag
            )
        else:
            log.debug(
                "job %s: client %s has gone; %s skipped", job.job_id, job.pid, event
            )

    def _retire(self, job: Job, state: str) -> None:
        """Move *job* to the finished jobs. Holding both locks."""
        job.state = state
        self._active.pop(job.job_id, None)
        self._finished[job.job_id] = job
        while len(self._finished) > self.keep:
            self._finished.popitem(last=False)

    @staticmethod
    def _remove_outputs(job: Job) -> None:
        """Delete the files *job* created."""
        while job.outputs:
            try:
                os.remove(job.outputs.pop())
            except OSError:
                pass

    # -----------------------------------------------------------------------
    # Commands (listener thread)
    # -----------------------------------------------------------------------

    def _handle_cancel(self, msg: dict, pid: int | None) -> None:
        job_id = msg.get("job_id")
        with self._lock:
            job = self._active.get(job_id) if isinstance(job_id, str) else None
        if job is None or not self._cancel(job, pid, msg):
            self._server.reply(
                pid, "error", message=f"no queued or running job '{job_id}'"
            )

    def _cancel(self, job: Job, pid: int | None, msg: dict) -> bool:
        with job.lock:
            # A job that has sent its last event can no longer be cancelled.
            if job.finished:
                return False
            job.cancelled = True
            job.cancel_event.set()
            self._server.reply(
                pid, "cancelled", job_id=job.job_id, **self._server.request_tag(msg)
            )
            if pid != job.pid and self._server.has_subscriber(job.pid):
                self._server.send_event(
                    "cancelled", job.pid, job_id=job.job_id, **job.tag
                )
            with self._lock:
                self._retire(job, "cancelled")
            return True

    def _handle_list_jobs(self, msg: dict, pid: int | None) -> None:
        with self._lock:
            jobs = [
                self.snapshot(job, position)
                for position, job in enumerate(self._active.values())
            ]
            jobs += [
                self.snapshot(job, None) for job in reversed(self._finished.values())
            ]
        self._server.reply(pid, "jobs", jobs=jobs)

    def _handle_get_job(self, msg: dict, pid: int | None) -> None:
        job_id = msg.get("job_id")
        entry = None
        if isinstance(job_id, str):
            with self._lock:
                if job_id in self._active:
                    entry = self.snapshot(
                        self._active[job_id], list(self._active).index(job_id)
                    )
                elif job_id in self._finished:
                    entry = self.snapshot(self._finished[job_id], None)
        if entry is None:
            self._server.reply(pid, "error", message=f"no job '{job_id}'")
            return
        self._server.reply(pid, "job", **entry)

    @staticmethod
    def snapshot(job: Job, position: int | None) -> dict:
        """*job* as ``list_jobs`` and ``get_job`` describe it: every key, always."""
        return {
            "job_id": job.job_id,
            "pid": job.pid,
            "path": job.path,
            "state": job.state,
            "position": position,
            "stage": job.stage,
            "done_s": job.done_s,
            "total_s": job.total_s,
            "files": job.files,
            "result": job.result,
            "message": job.message,
        }

    # -----------------------------------------------------------------------
    # Stopping
    # -----------------------------------------------------------------------

    def cancel_all(self) -> None:
        """Cancel every queued and running job quietly: the server is stopping."""
        with self._lock:
            jobs = list(self._active.values())
        for job in jobs:
            with job.lock:
                if job.finished:
                    continue
                job.cancelled = True
                job.cancel_event.set()
                with self._lock:
                    self._retire(job, "cancelled")
