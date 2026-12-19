"""
© 2025–2026, Stefan Webb. Some Rights Reserved.

Except where otherwise noted, this work is licensed under a
Creative Commons Attribution-ShareAlike 4.0 International License
https://creativecommons.org/licenses/by-sa/4.0/deed.en

AMTServer — ToolServer subclass that transcribes audio files to MIDI.

Commands
--------
transcribe
    Queue the audio file at an absolute ``path``. Answered at once with
    ``job_queued``; the job's events (``job_started``, ``progress``,
    ``tracks``, ``notes``, ``transcribed``) follow, to that client alone.

cancel
    Cancel one of the caller's queued or running jobs. ``cancelled`` is the
    job's last event.

list_jobs, list_components
    The queued and running jobs; the backends and what each can do.

Jobs run one at a time, in the order they arrive, on the single worker thread
that loaded the model. A job that fails is answered with ``error`` carrying
its ``job_id``; the next job runs as usual.
"""

import contextlib
import importlib
import logging
import os
import threading
import time
import uuid
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from enum import Enum
from pathlib import Path

from pydantic import BaseModel, Field, field_validator, model_validator

from named_pipes.amt.backends import (
    BACKENDS,
    AMTBackend,
    JobContext,
    Note,
    Track,
    TranscribeOptions,
    create_backend,
)
from named_pipes.amt.midi import write_midi
from named_pipes.paths import amt_output_dir
from named_pipes.tools.model_server import ModelServer, ModelWorker

log = logging.getLogger(__name__)

__all__ = ["AMTConfig", "AMTServer", "AMTState"]

#: The fields of each row of a ``notes`` event, in order.
COLUMNS = ["onset", "offset", "pitch", "velocity", "track", "conf"]
#: Most rows in one ``notes`` event; a bigger batch is split.
MAX_ROWS = 1000


class AMTState(Enum):
    LOADING = "loading"
    IDLE = "idle"
    TRANSCRIBING = "transcribing"
    ERROR = "error"


class AMTConfig(BaseModel):
    name: str = "amt"
    backend: str = "dettato"
    model: str | None = None
    backend_kwargs: dict = Field(default_factory=dict)
    #: Where MIDI files go when a request names no ``out_dir``. Unset: a
    #: folder per job beside the server's pipe (``paths.amt_output_dir``).
    out_dir: str | None = None
    description: str = "🎼 Audio-to-MIDI transcription server over a named pipe."
    help_text: str | None = None
    verbose: bool = True

    @field_validator("backend")
    @classmethod
    def _known_backend(cls, value: str) -> str:
        if value not in BACKENDS:
            raise ValueError(
                f"unknown AMT backend {value!r}; known backends: {', '.join(BACKENDS)}"
            )
        return value

    @field_validator("out_dir")
    @classmethod
    def _absolute_out_dir(cls, value: str | None) -> str | None:
        if value is not None and not os.path.isabs(value):
            raise ValueError(f"out_dir must be an absolute path, not {value!r}")
        return value

    @model_validator(mode="after")
    def _backend_model(self) -> "AMTConfig":
        BACKENDS[self.backend].check_model(self.model)
        return self


class _JobFailed(Exception):
    """The backend sent something the server cannot use."""


@dataclass(eq=False)
class _Job:
    job_id: str
    pid: int
    path: str
    output: str
    instruments: list[str] | None
    tag: dict
    state: str = "queued"
    #: Held while sending the job's events and while cancelling it.
    lock: threading.Lock = field(default_factory=threading.Lock)
    cancel_event: threading.Event = field(default_factory=threading.Event)
    cancelled: bool = False
    created_file: bool = False


class AMTServer(ModelServer):
    """ToolServer subclass that transcribes audio files to MIDI.

    The backend is chosen with ``AMTConfig.backend`` (see
    ``named_pipes.amt.backends``). Pass *backend* to inject a ready-made
    (unloaded) one, e.g. in tests.

    ``transcribe`` command::

        {"pid": ..., "cmd": "transcribe", "path": "/abs/song.wav"}

    Replies with ``job_queued {job_id, position, warnings}``, then sends the
    job's events to the caller alone, ending with ``transcribed {job_id,
    midi, ...}`` or ``error {job_id, message}``.
    """

    kind = "amt"
    loading_state = AMTState.LOADING
    ready_state = AMTState.IDLE
    error_state = AMTState.ERROR

    def __init__(
        self, config: AMTConfig | None = None, backend: AMTBackend | None = None
    ):
        config = config if config is not None else AMTConfig()
        super().__init__(
            config.name,
            description=config.description,
            help_text=config.help_text,
            verbose=config.verbose,
        )
        self.config = config
        self.backend = backend or create_backend(
            config.backend, config.model, config.backend_kwargs
        )
        #: Queued and running jobs, oldest first: a job's position is its index.
        self._jobs: OrderedDict[str, _Job] = OrderedDict()
        self._jobs_lock = threading.Lock()

        # Registered before the model is there, so a job sent while it loads
        # waits its turn behind the load instead of being refused.
        self.handler("transcribe")(self._handle_transcribe)
        self.handler("cancel")(self._handle_cancel)
        self.handler("list_jobs")(self._handle_list_jobs)
        self.handler("list_components")(self._handle_list_components)

        self.set_state(AMTState.LOADING)
        # One thread loads the model and runs every job, one at a time.
        self._worker = ModelWorker(
            f"{config.name}-model",
            self._load,
            self._load_succeeded,
            self._load_failed,
        )
        self._worker.start()

    def _load(self) -> None:
        # The MIDI writer needs mido: without it no job could finish, so the
        # load fails with the install hint instead.
        importlib.import_module("mido")
        self.backend.load()

    def _list_interfaces(self) -> list[str]:
        return [*super()._list_interfaces(), "amt"]

    def _get_config(self) -> dict:
        return {
            "backend": self.config.backend,
            "model": self.config.model,
            "backend_kwargs": self.config.backend_kwargs,
            "out_dir": self.config.out_dir,
        }

    def wait_idle(self, timeout: float | None = None) -> bool:
        """Block until every job received so far has finished."""
        return self._worker.wait_idle(timeout)

    # -----------------------------------------------------------------------
    # Verbose logging
    # -----------------------------------------------------------------------

    def msg_handler_fn(self, msg: dict, pid: int | None):
        self._trace(">>", msg.get("cmd"), msg)
        super().msg_handler_fn(msg, pid)

    def send_event(self, event: str, pid: int | None = None, **kwargs):
        self._trace("<<", event, {"event": event, **kwargs})
        super().send_event(event, pid, **kwargs)

    # -----------------------------------------------------------------------
    # Command handlers
    # -----------------------------------------------------------------------

    def _handle_transcribe(self, msg: dict, pid: int | None):
        tag = self.request_tag(msg)

        def refuse(message: str) -> None:
            self.reply(pid, "error", message=message, **tag)

        if pid is None:
            return  # nobody to send the job's events to
        if self._load_error is not None:
            refuse(f"model failed to load: {self._load_error}")
            return
        path = msg.get("path")
        if not isinstance(path, str) or not os.path.isabs(path):
            refuse(
                "'path' must be an absolute path: the server's working directory "
                "is not the client's"
            )
            return
        if not os.path.isfile(path) or not os.access(path, os.R_OK):
            refuse(f"no readable file at '{path}'")
            return
        out_dir = msg.get("out_dir")
        if out_dir is not None and (
            not isinstance(out_dir, str) or not os.path.isabs(out_dir)
        ):
            refuse("'out_dir' must be an absolute path")
            return
        instruments = msg.get("instruments")
        warnings: list[str] = []
        if instruments is not None:
            if not isinstance(instruments, list) or not all(
                isinstance(name, str) for name in instruments
            ):
                refuse("'instruments' must be a list of strings")
                return
            if not instruments:
                instruments = None  # an empty list is no hint
            elif self.backend.capabilities.instrument_hint:
                unknown = [n for n in instruments if n not in self.backend.instruments]
                if unknown:
                    refuse(
                        f"unknown instruments {unknown}; "
                        f"valid: {', '.join(self.backend.instruments)}"
                    )
                    return
            else:
                warnings.append(
                    f"backend '{self.backend.name}' does not take an instrument "
                    "hint; 'instruments' was ignored"
                )
                instruments = None

        job_id = uuid.uuid4().hex
        folder = out_dir or self.config.out_dir or amt_output_dir(self.name, job_id)
        output = os.path.abspath(os.path.join(folder, f"{Path(path).stem}.mid"))
        job = _Job(job_id, pid, path, output, instruments, tag)
        with self._jobs_lock:
            if os.path.exists(output) or any(
                j.output == output for j in self._jobs.values()
            ):
                refuse(f"the output file '{output}' already exists or is in use")
                return
            position = len(self._jobs)
            self._jobs[job_id] = job
        self.reply(
            pid,
            "job_queued",
            job_id=job_id,
            position=position,
            warnings=warnings,
            **tag,
        )
        self._worker.submit(lambda: self._run_job(job))

    def _handle_cancel(self, msg: dict, pid: int | None):
        job_id = msg.get("job_id")
        with self._jobs_lock:
            job = self._jobs.get(job_id) if isinstance(job_id, str) else None
        if job is not None and job.pid != pid:
            self.reply(
                pid, "error", message=f"job '{job_id}' belongs to another client"
            )
            return
        with job.lock if job is not None else contextlib.nullcontext():
            # A job that has sent its last event can no longer be cancelled.
            if job is None or job.cancelled or job.state == "finished":
                self.reply(pid, "error", message=f"no queued or running job '{job_id}'")
                return
            job.cancelled = True
            job.cancel_event.set()
            self.reply(pid, "cancelled", job_id=job.job_id, **self.request_tag(msg))
        self._forget(job)

    def _handle_list_jobs(self, msg: dict, pid: int | None):
        with self._jobs_lock:
            jobs = [
                {
                    "job_id": job.job_id,
                    "pid": job.pid,
                    "path": job.path,
                    "state": job.state,
                    "position": position,
                }
                for position, job in enumerate(self._jobs.values())
            ]
        self.reply(pid, "jobs", jobs=jobs)

    def _handle_list_components(self, msg: dict, pid: int | None):
        # The loaded backend's runtime can name its device, e.g. "torch/mps".
        backends = {
            name: {
                "description": cls.description,
                "license": cls.license,
                "runtime": (
                    self.backend.runtime if name == self.backend.name else cls.runtime
                ),
                "default_model": cls.default_model,
                "capabilities": asdict(cls.capabilities),
                "instruments": (
                    list(cls.instruments) if cls.capabilities.instrument_hint else None
                ),
            }
            for name, cls in BACKENDS.items()
        }
        self.reply(pid, "components", components={"backend": backends})

    # -----------------------------------------------------------------------
    # Clients that leave
    # -----------------------------------------------------------------------

    def unsubscribe(self, pid: int):
        super().unsubscribe(pid)
        with self._jobs_lock:
            jobs = [job for job in self._jobs.values() if job.pid == pid]
        for job in jobs:
            self._abandon(job)

    def _abandon(self, job: _Job) -> None:
        """Cancel *job* without telling anyone: its client has gone."""
        with self._jobs_lock:
            self._jobs.pop(job.job_id, None)
        with job.lock:
            if job.state != "finished":
                job.cancelled = True
                job.cancel_event.set()

    # -----------------------------------------------------------------------
    # Jobs (worker thread)
    # -----------------------------------------------------------------------

    def _send(self, job: _Job, send: Callable[[], None], last: bool = False) -> bool:
        """Call *send* unless *job* is cancelled; True if it was called.

        Holding the job's lock, so that nothing follows ``cancelled``. Once
        the *last* event is sent, the job can no longer be cancelled.
        """
        with job.lock:
            if job.cancelled:
                return False
            if last:
                job.state = "finished"
            send()
            return True

    def _run_job(self, job: _Job) -> None:
        if job.cancelled:
            return
        if not self.has_subscriber(job.pid):
            self._abandon(job)
            return
        if self._load_error is not None:
            self._send(
                job,
                lambda: self.reply(
                    job.pid,
                    "error",
                    job_id=job.job_id,
                    message=f"model failed to load: {self._load_error}",
                    **job.tag,
                ),
                last=True,
            )
            self._forget(job)
            return
        with self._jobs_lock:
            job.state = "running"
        self.set_state(AMTState.TRANSCRIBING)
        started = time.monotonic()
        ctx = _JobContext(self, job)
        try:
            self.backend.transcribe(
                job.path, TranscribeOptions(instruments=job.instruments), ctx
            )
            if not job.cancelled:
                ctx.finish()
                os.makedirs(os.path.dirname(job.output), exist_ok=True)
                write_midi(job.output, ctx.track_list, ctx.all_notes)
                job.created_file = True
                seconds = time.monotonic() - started
                duration = ctx.duration_s
                self._send(
                    job,
                    lambda: self.reply(
                        job.pid,
                        "transcribed",
                        job_id=job.job_id,
                        midi=job.output,
                        n_notes=len(ctx.all_notes),
                        seconds=seconds,
                        rtf=seconds / duration if duration else None,
                        **job.tag,
                    ),
                    last=True,
                )
        except Exception as exc:
            log.exception("%s: job %s failed", self._tool_name, job.job_id)
            self._remove_output(job)
            message = (
                str(exc)
                if isinstance(exc, _JobFailed)
                else f"{type(exc).__name__}: {exc}"
            )
            self._send(
                job,
                lambda: self.reply(
                    job.pid, "error", job_id=job.job_id, message=message, **job.tag
                ),
                last=True,
            )
        finally:
            if job.cancelled:
                self._remove_output(job)
            self._forget(job)
            if self._load_error is None:
                self.set_state(AMTState.IDLE)

    def _forget(self, job: _Job) -> None:
        with self._jobs_lock:
            self._jobs.pop(job.job_id, None)

    @staticmethod
    def _remove_output(job: _Job) -> None:
        """Delete the file *job* wrote, if it wrote one."""
        if job.created_file:
            job.created_file = False
            try:
                os.remove(job.output)
            except OSError:
                pass

    # -----------------------------------------------------------------------
    # Cleanup
    # -----------------------------------------------------------------------

    def close(self):
        worker = getattr(self, "_worker", None)
        if worker is not None:
            worker.stop()
        super().close()


class _JobContext(JobContext):
    """Checks what a backend sends, slices it into events and sends them.

    The first thing the backend sends that the server cannot use fails the
    job: it is raised to the backend and raised again by :meth:`finish`, in
    case the backend caught it.
    """

    def __init__(self, server: AMTServer, job: _Job):
        self.cancel_event = job.cancel_event
        self._server = server
        self._job = job
        self._capabilities = server.backend.capabilities
        self._started = False
        self._progress_sent = False
        #: ``(done_s, total_s)`` of the last ``progress`` sent.
        self._last_progress: tuple[float, float | None] | None = None
        self._last_t1: float | None = None
        self._notes_sent = False
        self._failure: _JobFailed | None = None
        self.duration_s: float | None = None
        self.track_list: list[Track] = []
        self._track_ids: set[int] = set()
        self.all_notes: list[Note] = []

    # --- the backend's calls ---

    def started(self, duration_s: float | None) -> None:
        if not self._accepting() or self._started:
            return
        self._send_started(None if duration_s is None else float(duration_s))

    def progress(self, done_s: float, total_s: float | None) -> None:
        if not self._accepting():
            return
        self._ensure_started()
        self._send_progress(float(done_s), None if total_s is None else float(total_s))

    def tracks(self, tracks: list[Track]) -> None:
        if not self._accepting():
            return
        if self.track_list:
            self._fail("tracks was sent twice")
        if not tracks:
            self._fail("tracks is empty")
        ids = [int(t.id) for t in tracks]
        if len(set(ids)) != len(ids):
            self._fail(f"duplicate track ids {ids}")
        for t in tracks:
            if not 0 <= int(t.program) <= 127:
                self._fail(f"track {t.id} has program {t.program}, outside 0-127")
        if len(tracks) > 1 and not self._capabilities.multitrack:
            self._fail(f"{len(tracks)} tracks from a backend without multitrack")
        self._ensure_started()
        self._ensure_progress()
        self.track_list = list(tracks)
        self._track_ids = set(ids)
        rows = [
            {
                "id": int(t.id),
                "name": str(t.name),
                "program": int(t.program),
                "is_drum": bool(t.is_drum),
            }
            for t in tracks
        ]
        server, job = self._server, self._job
        server._send(
            job,
            lambda: server.reply(
                job.pid, "tracks", job_id=job.job_id, tracks=rows, **job.tag
            ),
        )

    def notes(self, t0: float, t1: float, notes: list[Note]) -> None:
        if not self._accepting():
            return
        t0, t1 = float(t0), float(t1)
        if not self.track_list:
            self._fail("notes was sent before tracks")
        if self._last_t1 is not None and t0 < self._last_t1:
            self._fail(
                f"a batch starts at {t0}, before the last one ended ({self._last_t1})"
            )
        checked = [self._check(note, t0, t1) for note in notes]
        self._ensure_started()
        self._ensure_progress()
        self._last_t1 = t1
        self.all_notes.extend(checked)
        self._send_notes(t0, t1, checked)

    # --- what the server adds ---

    def finish(self) -> None:
        """Send what the backend left out before ``transcribed``.

        Raises the failure the backend was told about, if any.
        """
        if self._failure is not None:
            raise self._failure
        if not self.track_list:
            raise _JobFailed("the backend sent no tracks")
        if not self._notes_sent:
            self._send_notes(0.0, self.duration_s or 0.0, [])
        last = self._last_progress
        total = last[1] if last is not None and last[1] is not None else self.duration_s
        if total is None:
            total = max(self._last_t1 or 0.0, last[0] if last is not None else 0.0)
        if last is None or last != (total, total):
            self._send_progress(total, total)

    def _accepting(self) -> bool:
        """False once the job is cancelled or has failed; cancels it if its
        client has gone."""
        job = self._job
        if job.cancelled or self._failure is not None:
            return False
        if not self._server.has_subscriber(job.pid):
            self._server._abandon(job)
            return False
        return True

    def _fail(self, message: str) -> None:
        self._failure = _JobFailed(f"the backend sent invalid output: {message}")
        raise self._failure

    def _check(self, note: Note, t0: float, t1: float) -> Note:
        """*note* as the server sends and writes it; fails the job if invalid."""
        caps = self._capabilities
        velocity = (
            None if not caps.velocity or note.velocity is None else int(note.velocity)
        )
        conf = None if not caps.confidence or note.conf is None else float(note.conf)
        checked = Note(
            float(note.onset),
            float(note.offset),
            int(note.pitch),
            velocity,
            int(note.track),
            conf,
        )
        if not 0 <= checked.pitch <= 127:
            self._fail(f"pitch {checked.pitch} is outside 0-127")
        if checked.offset < checked.onset:
            self._fail(
                f"a note ends ({checked.offset}) before it starts ({checked.onset})"
            )
        if velocity is not None and not 1 <= velocity <= 127:
            self._fail(f"velocity {velocity} is outside 1-127")
        if checked.track not in self._track_ids:
            self._fail(f"unknown track id {checked.track}")
        if not t0 <= checked.onset <= t1:
            self._fail(f"onset {checked.onset} is outside the batch [{t0}, {t1}]")
        return checked

    def _ensure_started(self) -> None:
        if not self._started:
            self._send_started(None)

    def _ensure_progress(self) -> None:
        if not self._progress_sent:
            self._send_progress(0.0, self.duration_s)

    def _send_started(self, duration_s: float | None) -> None:
        self._started = True
        self.duration_s = duration_s
        server, job = self._server, self._job
        server._send(
            job,
            lambda: server.reply(
                job.pid,
                "job_started",
                job_id=job.job_id,
                backend=server.backend.name,
                duration_s=duration_s,
                **job.tag,
            ),
        )

    def _send_progress(self, done_s: float, total_s: float | None) -> None:
        self._progress_sent = True
        self._last_progress = (done_s, total_s)
        server, job = self._server, self._job
        server._send(
            job,
            lambda: server.reply(
                job.pid,
                "progress",
                job_id=job.job_id,
                done_s=done_s,
                total_s=total_s,
                **job.tag,
            ),
        )

    def _send_notes(self, t0: float, t1: float, notes: list[Note]) -> None:
        """One ``notes`` event, or several of at most ``MAX_ROWS`` rows.

        A split batch is sorted by onset; each slice's interval runs from its
        first onset (the batch's ``t0`` for the first) to the next slice's
        first onset (the batch's ``t1`` for the last), both ends included.
        """
        self._notes_sent = True
        if len(notes) <= MAX_ROWS:
            slices = [(t0, t1, notes)]
        else:
            ordered = sorted(notes, key=lambda n: n.onset)
            chunks = [
                ordered[i : i + MAX_ROWS] for i in range(0, len(ordered), MAX_ROWS)
            ]
            starts = [t0] + [chunk[0].onset for chunk in chunks[1:]]
            ends = [chunk[0].onset for chunk in chunks[1:]] + [t1]
            slices = list(zip(starts, ends, chunks, strict=True))
        for start, end, chunk in slices:
            self._send_slice(start, end, chunk)

    def _send_slice(self, t0: float, t1: float, notes: list[Note]) -> None:
        rows = [
            [n.onset, n.offset, n.pitch, n.velocity, n.track, n.conf] for n in notes
        ]
        server, job = self._server, self._job
        server._send(
            job,
            lambda: server.reply(
                job.pid,
                "notes",
                job_id=job.job_id,
                t0=t0,
                t1=t1,
                columns=COLUMNS,
                rows=rows,
                **job.tag,
            ),
        )
