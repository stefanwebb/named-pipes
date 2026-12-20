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
    ``tracks``, ``notes``, ``job_done``) follow, to that client alone.

list_components
    The backends and what each can do.

cancel, list_jobs, get_job
    The job queue's commands (``named_pipes.tools.jobs``): any client may
    cancel any job, and finished jobs are remembered.

Jobs run one at a time, in the order they arrive, on the single worker thread
that loaded the model. A job keeps running when its client leaves. A job that
fails is answered with ``error`` carrying its ``job_id``; the next job runs as
usual.
"""

import importlib
import logging
import os
import time
import uuid
from dataclasses import asdict, dataclass
from enum import Enum
from pathlib import Path

from pydantic import BaseModel, Field, field_validator, model_validator

from named_pipes import models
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
from named_pipes.paths import job_output_dir
from named_pipes.tools.jobs import Job, JobFailed, JobQueue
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
    #: folder per job beside the server's pipe (``paths.job_output_dir``).
    out_dir: str | None = None
    #: How many queued and running jobs one client pid may have; a
    #: ``transcribe`` over it is refused. Unset: no limit. The pid is what the
    #: client claims, so this stops a careless client, not a hostile one.
    max_active_per_pid: int | None = Field(default=None, ge=1)
    #: Load a model the model registry does not list for the backend.
    allow_unvetted: bool = False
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
        # Only what the model registry lists for the backend, unless allowed.
        entry = models.resolve(
            "amt",
            "model",
            self.model,
            backend=self.backend,
            allow_unvetted=self.allow_unvetted,
        )
        if entry is not None and self.model == entry.alias:
            self.model = entry.model  # an alias names what the backend loads
        return self

    def registry_entry(self) -> models.Entry | None:
        """The model's entry in the model registry; None for an unlisted one."""
        return models.resolve(
            "amt", "model", self.model, backend=self.backend, allow_unvetted=True
        )


class _JobFailed(JobFailed):
    """The backend sent something the server cannot use."""


@dataclass(eq=False)
class _AMTJob(Job):
    #: Absolute path of the MIDI file to write.
    output: str = ""
    instruments: list[str] | None = None


class AMTServer(ModelServer):
    """ToolServer subclass that transcribes audio files to MIDI.

    The backend is chosen with ``AMTConfig.backend`` (see
    ``named_pipes.amt.backends``). Pass *backend* to inject a ready-made
    (unloaded) one, e.g. in tests.

    ``transcribe`` command::

        {"pid": ..., "cmd": "transcribe", "path": "/abs/song.wav"}

    Replies with ``job_queued {job_id, position, warnings}``, then sends the
    job's events to the caller alone, ending with ``job_done {job_id, files:
    {midi}, result: {n_notes}, ...}`` or ``error {job_id, message}``. The
    queue itself, with ``cancel``, ``list_jobs`` and ``get_job``, is
    :attr:`jobs`.
    """

    kind = "amt"
    registry_server = "amt"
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
        # One thread loads the model and runs every job, one at a time.
        self._worker = ModelWorker(
            f"{config.name}-model",
            self._load,
            self._load_succeeded,
            self._load_failed,
        )
        self.jobs = JobQueue(
            self, self._worker, max_active_per_pid=config.max_active_per_pid
        )

        # Registered before the model is there, so a job sent while it loads
        # waits its turn behind the load instead of being refused.
        self.jobs.register()
        self.handler("transcribe")(self._handle_transcribe)
        self.handler("list_components")(self._handle_list_components)

        self.set_state(AMTState.LOADING)
        self._announce_models()
        self._worker.start()

    def _load(self) -> None:
        # The MIDI writer needs mido: without it no job could finish, so the
        # load fails with the install hint instead.
        importlib.import_module("mido")
        self.backend.load()

    def _list_interfaces(self) -> list[str]:
        return [*super()._list_interfaces(), "jobs", "models", "amt"]

    def _models_in_use(self) -> dict[str, models.Entry | None]:
        return {"model": self.config.registry_entry()}

    def _get_config(self) -> dict:
        return {
            "backend": self.config.backend,
            "model": self.config.model,
            "backend_kwargs": self.config.backend_kwargs,
            "out_dir": self.config.out_dir,
            "max_active_per_pid": self.config.max_active_per_pid,
            "registry": self._registry_config(),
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

    def send_event(self, event: str, pid: int | None = None, /, **kwargs):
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
        folder = out_dir or self.config.out_dir or job_output_dir(self.name, job_id)
        output = os.path.abspath(os.path.join(folder, f"{Path(path).stem}.mid"))
        job = _AMTJob(job_id, pid, path, tag, output=output, instruments=instruments)

        def free(active: list[Job]) -> str | None:
            if os.path.exists(output) or any(
                isinstance(j, _AMTJob) and j.output == output for j in active
            ):
                return f"the output file '{output}' already exists or is in use"
            return None

        position = self.jobs.add(job, free)
        if isinstance(position, str):
            refuse(position)
            return
        self.reply(
            pid,
            "job_queued",
            job_id=job_id,
            position=position,
            warnings=warnings,
            **tag,
        )
        self.jobs.submit(job, self._run_job)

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
    # Jobs (worker thread)
    # -----------------------------------------------------------------------

    def _run_job(self, job: Job) -> None:
        assert isinstance(job, _AMTJob)
        if self._load_error is not None:
            self.jobs.fail(job, f"model failed to load: {self._load_error}")
            return
        self.set_state(AMTState.TRANSCRIBING)
        started = time.monotonic()
        ctx = _JobContext(self, job)
        try:
            self.backend.transcribe(
                job.path, TranscribeOptions(instruments=job.instruments), ctx
            )
            if job.cancelled:
                return
            ctx.finish()
            os.makedirs(os.path.dirname(job.output), exist_ok=True)
            write_midi(job.output, ctx.track_list, ctx.all_notes)
            job.outputs.append(job.output)
            seconds = time.monotonic() - started
            duration = ctx.duration_s
            self.jobs.done(
                job,
                {"midi": job.output},
                {"n_notes": len(ctx.all_notes)},
                seconds=seconds,
                rtf=seconds / duration if duration else None,
            )
        finally:
            if self._load_error is None:
                self.set_state(AMTState.IDLE)

    # -----------------------------------------------------------------------
    # Cleanup
    # -----------------------------------------------------------------------

    def close(self):
        jobs = getattr(self, "jobs", None)
        if jobs is not None:
            jobs.cancel_all()  # quietly, so that a long job stops promptly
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

    def __init__(self, server: AMTServer, job: _AMTJob):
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
        self._server.jobs.send(self._job, "tracks", tracks=rows)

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
        """Send what the backend left out before ``job_done``.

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
        """False once the job is cancelled or has failed."""
        return not self._job.cancelled and self._failure is None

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
        server = self._server
        server.jobs.send(
            self._job,
            "job_started",
            backend=server.backend.name,
            duration_s=duration_s,
        )

    def _send_progress(self, done_s: float, total_s: float | None) -> None:
        self._progress_sent = True
        self._last_progress = (done_s, total_s)
        self._server.jobs.progress(self._job, "transcribing", done_s, total_s)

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
        self._server.jobs.send(
            self._job, "notes", t0=t0, t1=t1, columns=COLUMNS, rows=rows
        )
