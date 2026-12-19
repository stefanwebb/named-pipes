"""
© 2025–2026, Stefan Webb. Some Rights Reserved.

Except where otherwise noted, this work is licensed under a
Creative Commons Attribution-ShareAlike 4.0 International License
https://creativecommons.org/licenses/by-sa/4.0/deed.en

STTBatchServer — ToolServer subclass that transcribes audio and video files.

Commands
--------
transcribe
    Queue the file at an absolute ``path``. Answered at once with
    ``job_queued``; the job's events (``job_started``, ``progress``,
    ``segment``, ``job_done``) follow, to that client alone.

render
    Write the files again from an edited JSON transcript
    (:mod:`named_pipes.stt_batch.render`), with new speaker names if asked.
    Answered at once with ``rendered``, without the queue or the model, so
    it works while a job runs and after the model failed to load.

list_components
    The backends and what each can do.

cancel, list_jobs, get_job
    The job queue's commands (``named_pipes.tools.jobs``): any client may
    cancel any job, and finished jobs are remembered.

Jobs run one at a time, in the order they arrive, on the single worker thread
that loaded the model. Each job decodes its file to 16 kHz mono
(:mod:`named_pipes.stt_batch.decode`), has the backend transcribe it, and
writes the files :mod:`named_pipes.stt_batch.formats` renders. A job that
fails or is cancelled leaves no files.

A job with ``diarize`` on a backend that cannot tell speakers apart is
diarized between decoding and transcribing (stage ``diarizing``), in a child
process (:mod:`named_pipes.stt_batch.diarize`); each segment the backend
sends is then labelled and split where the speaker changes.
"""

import logging
import os
import re
import sys
import time
import uuid
from dataclasses import asdict, dataclass, field
from enum import Enum
from pathlib import Path

from pydantic import BaseModel, Field, field_validator, model_validator

from named_pipes.paths import job_output_dir
from named_pipes.stt_batch import decode, formats, render
from named_pipes.stt_batch.backends import (
    BACKENDS,
    JobContext,
    Segment,
    STTBatchBackend,
    TranscribeOptions,
    create_backend,
)
from named_pipes.stt_batch.diarize import (
    DIARIZERS,
    Turn,
    assign_speakers,
    run_diarization,
)
from named_pipes.tools.jobs import Job, JobFailed, JobQueue
from named_pipes.tools.model_server import ModelServer, ModelWorker

log = logging.getLogger(__name__)

__all__ = ["STTBatchConfig", "STTBatchServer", "STTBatchState"]

#: The shape of a language code: ``en``, ``pt-BR``, ``zh-Hant-TW``.
LANGUAGE_CODE = re.compile(r"^[A-Za-z]{2,3}(-[A-Za-z0-9]{2,8})*$")


class STTBatchState(Enum):
    LOADING = "loading"
    IDLE = "idle"
    TRANSCRIBING = "transcribing"
    ERROR = "error"


def _default_backend() -> str:
    """Parakeet on macOS, the stub elsewhere."""
    return "parakeet" if sys.platform == "darwin" else "stub"


class STTBatchConfig(BaseModel):
    name: str = "stt-batch"
    backend: str = Field(default_factory=_default_backend)
    model: str | None = None
    backend_kwargs: dict = Field(default_factory=dict)
    #: Labels speakers for a backend without diarization (``diarize.DIARIZERS``).
    diarizer: str = "pyannote"
    diarizer_kwargs: dict = Field(default_factory=dict)
    #: Where files go when a request names no ``out_dir``. Unset: a folder
    #: per job beside the server's pipe (``paths.job_output_dir``).
    out_dir: str | None = None
    description: str = (
        "📝 Speech-to-text server for audio and video files, with Premiere and "
        "caption output, over a named pipe."
    )
    help_text: str | None = None
    verbose: bool = True

    @field_validator("backend")
    @classmethod
    def _known_backend(cls, value: str) -> str:
        if value not in BACKENDS:
            raise ValueError(
                f"unknown STT-batch backend {value!r}; "
                f"known backends: {', '.join(BACKENDS)}"
            )
        return value

    @field_validator("diarizer")
    @classmethod
    def _known_diarizer(cls, value: str) -> str:
        if value not in DIARIZERS:
            raise ValueError(
                f"unknown STT-batch diarizer {value!r}; "
                f"known diarizers: {', '.join(DIARIZERS)}"
            )
        return value

    @field_validator("out_dir")
    @classmethod
    def _absolute_out_dir(cls, value: str | None) -> str | None:
        if value is not None and not os.path.isabs(value):
            raise ValueError(f"out_dir must be an absolute path, not {value!r}")
        return value

    @model_validator(mode="after")
    def _backend_model(self) -> "STTBatchConfig":
        BACKENDS[self.backend].check_model(self.model)
        return self


class _JobFailed(JobFailed):
    """The backend sent something the server cannot use."""


@dataclass(eq=False)
class _STTBatchJob(Job):
    language: str | None = None
    diarize: bool = False
    num_speakers: int | None = None
    vocabulary: list[str] | None = None
    #: Absolute path of each file to write, by output name.
    paths: dict[str, str] = field(default_factory=dict)


class STTBatchServer(ModelServer):
    """ToolServer subclass that transcribes audio and video files.

    The backend is chosen with ``STTBatchConfig.backend`` (see
    ``named_pipes.stt_batch.backends``). Pass *backend* to inject a
    ready-made (unloaded) one, e.g. in tests.

    ``transcribe`` command::

        {"pid": ..., "cmd": "transcribe", "path": "/abs/talk.mp4",
         "outputs": ["premiere", "srt"]}

    Replies with ``job_queued {job_id, position, warnings}``, then sends the
    job's events to the caller alone, ending with ``job_done {job_id, files:
    {json, ...}, result: {duration_s, n_segments, language, speakers, failed,
    warnings}, ...}`` or ``error {job_id, message}``. The queue itself, with
    ``cancel``, ``list_jobs`` and ``get_job``, is :attr:`jobs`.

    ``render`` command::

        {"pid": ..., "cmd": "render", "transcript": "/abs/talk.json",
         "outputs": ["premiere", "srt"], "speaker_names": {"S1": "Ada"},
         "overwrite": true}

    Replies with ``rendered {files, warnings}`` or ``error {message}``,
    straight from the listener thread.
    """

    kind = "stt-batch"
    loading_state = STTBatchState.LOADING
    ready_state = STTBatchState.IDLE
    error_state = STTBatchState.ERROR

    def __init__(
        self,
        config: STTBatchConfig | None = None,
        backend: STTBatchBackend | None = None,
    ):
        config = config if config is not None else STTBatchConfig()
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
            self.backend.load,
            self._load_succeeded,
            self._load_failed,
        )
        self.jobs = JobQueue(self, self._worker)

        # Registered before the model is there, so a job sent while it loads
        # waits its turn behind the load instead of being refused.
        self.jobs.register()
        self.handler("transcribe")(self._handle_transcribe)
        # Answered on the listener thread: never waits for the model or a job.
        self.handler("render")(self._handle_render)
        self.handler("list_components")(self._handle_list_components)

        self.set_state(STTBatchState.LOADING)
        self._worker.start()

    def _list_interfaces(self) -> list[str]:
        return [*super()._list_interfaces(), "jobs", "stt-batch"]

    def _get_config(self) -> dict:
        return {
            "backend": self.config.backend,
            "model": self.config.model,
            "backend_kwargs": self.config.backend_kwargs,
            "diarizer": self.config.diarizer,
            "diarizer_kwargs": self.config.diarizer_kwargs,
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
        backend = self.backend
        warnings: list[str] = []

        language = msg.get("language")
        if language is not None:
            if not isinstance(language, str) or not LANGUAGE_CODE.match(language):
                refuse("'language' must be a language code such as 'en' or 'pt-BR'")
                return
            if not _supported(language, backend.languages):
                refuse(
                    f"backend '{backend.name}' does not support language "
                    f"'{language}'; supported: {', '.join(backend.languages)}"
                )
                return

        diarize = msg.get("diarize", False)
        if not isinstance(diarize, bool):
            refuse("'diarize' must be true or false")
            return
        if diarize and not backend.capabilities.diarization:
            diarizer = DIARIZERS[self.config.diarizer]
            if not diarizer.available():
                refuse(
                    f"backend '{backend.name}' cannot tell speakers apart, and the "
                    f"'{diarizer.name}' diarizer that labels them needs "
                    f'{diarizer.package}: pip install "named-pipes[diarize]"'
                )
                return

        num_speakers = msg.get("num_speakers")
        if num_speakers is not None:
            if (
                not isinstance(num_speakers, int)
                or isinstance(num_speakers, bool)
                or num_speakers < 1
            ):
                refuse("'num_speakers' must be a whole number of at least 1")
                return
            if not diarize:
                warnings.append(
                    "'num_speakers' is used only with 'diarize': true; it was ignored"
                )
                num_speakers = None

        vocabulary = msg.get("vocabulary")
        if vocabulary is not None:
            if not isinstance(vocabulary, list) or not all(
                isinstance(word, str) for word in vocabulary
            ):
                refuse("'vocabulary' must be a list of strings")
                return
            if not vocabulary:
                vocabulary = None  # an empty list is no hint
            elif not backend.capabilities.vocabulary:
                warnings.append(
                    f"backend '{backend.name}' does not take a vocabulary; "
                    "'vocabulary' was ignored"
                )
                vocabulary = None

        outputs = msg.get("outputs", list(formats.OUTPUTS))
        if not isinstance(outputs, list) or not all(
            isinstance(name, str) for name in outputs
        ):
            refuse("'outputs' must be a list of strings")
            return
        unknown = [name for name in outputs if name not in formats.OUTPUTS]
        if unknown:
            refuse(f"unknown outputs {unknown}; valid: {', '.join(formats.OUTPUTS)}")
            return
        wanted = [name for name in formats.OUTPUTS if name == "json" or name in outputs]

        job_id = uuid.uuid4().hex
        folder = out_dir or self.config.out_dir or job_output_dir(self.name, job_id)
        stem = Path(path).stem
        paths = {
            name: os.path.abspath(os.path.join(folder, formats.file_name(stem, name)))
            for name in wanted
        }
        job = _STTBatchJob(
            job_id,
            pid,
            path,
            tag,
            language=language,
            diarize=diarize,
            num_speakers=num_speakers,
            vocabulary=vocabulary,
            paths=paths,
        )

        def free(active: list[Job]) -> str | None:
            in_use = {
                p
                for j in active
                if isinstance(j, _STTBatchJob)
                for p in j.paths.values()
            }
            for output in paths.values():
                if os.path.exists(output) or output in in_use:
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

    def _handle_render(self, msg: dict, pid: int | None):
        if pid is None:
            return  # nobody to answer
        tag = self.request_tag(msg)
        try:
            files, warnings = self._render(msg)
        except (render.RenderError, OSError) as exc:
            self.reply(pid, "error", message=str(exc), **tag)
            return
        self.reply(pid, "rendered", files=files, warnings=warnings, **tag)

    def _render(self, msg: dict) -> tuple[dict[str, str], list[str]]:
        """Check a ``render`` request, then write its files: ``files, warnings``.

        Every check comes before anything is written; a refusal or a failed
        write raises :class:`render.RenderError` with the message to send.
        """
        transcript = msg.get("transcript")
        if not isinstance(transcript, str) or not os.path.isabs(transcript):
            raise render.RenderError(
                "'transcript' must be an absolute path: the server's working "
                "directory is not the client's"
            )
        doc = render.load_transcript(transcript)

        outputs = msg.get("outputs")
        if (
            not isinstance(outputs, list)
            or not outputs
            or not all(isinstance(name, str) for name in outputs)
        ):
            raise render.RenderError("'outputs' must be a non-empty list of strings")
        unknown = [name for name in outputs if name not in formats.OUTPUTS]
        if unknown:
            raise render.RenderError(
                f"unknown outputs {unknown}; valid: {', '.join(formats.OUTPUTS)}"
            )
        wanted = [name for name in formats.OUTPUTS if name in outputs]

        out_dir = msg.get("out_dir")
        if out_dir is not None and (
            not isinstance(out_dir, str) or not os.path.isabs(out_dir)
        ):
            raise render.RenderError("'out_dir' must be an absolute path")
        overwrite = msg.get("overwrite", False)
        if not isinstance(overwrite, bool):
            raise render.RenderError("'overwrite' must be true or false")

        doc, rebuilt = render.reconcile(doc)
        names = msg.get("speaker_names")
        renamed = render.apply_speaker_names(doc, names) if names is not None else False

        source = os.path.abspath(transcript)
        folder = out_dir or os.path.dirname(source)
        stem = Path(transcript).stem
        paths = {
            name: os.path.abspath(os.path.join(folder, formats.file_name(stem, name)))
            for name in wanted
        }
        update_source = overwrite and (renamed or rebuilt)
        if not overwrite:
            for path in paths.values():
                if os.path.lexists(path):
                    raise render.RenderError(
                        f"the output file '{path}' already exists; "
                        'pass "overwrite": true to replace it'
                    )
        in_use = {
            p
            for job in self.jobs.active()
            if isinstance(job, _STTBatchJob)
            for p in job.paths.values()
        }
        for path in [*paths.values(), *([source] if update_source else [])]:
            if path in in_use:
                raise render.RenderError(
                    f"the output file '{path}' is in use by a queued or running job"
                )

        os.makedirs(folder, exist_ok=True)
        contents = render.render_files(doc, wanted)
        writes = [(paths[name], contents[name]) for name in wanted]
        if update_source and paths.get("json") != source:
            writes.append((source, formats.to_json(doc)))
        written: list[str] = []
        for path, text in writes:
            try:
                render.write_atomic(path, text, replace=overwrite)
            except (render.RenderError, OSError) as exc:
                cause = (
                    str(exc)
                    if isinstance(exc, render.RenderError)
                    else f"could not write '{path}': {exc}"
                )
                done = f"; already written: {written}" if written else ""
                raise render.RenderError(cause + done) from None
            written.append(path)

        warnings = []
        if names and not overwrite:
            warnings.append(
                f"the speaker names were not saved in '{transcript}'; "
                'pass "overwrite": true to save them'
            )
        return paths, warnings

    def _handle_list_components(self, msg: dict, pid: int | None):
        # The loaded backend's runtime can name its device, e.g. "mlx".
        backends = {
            name: {
                "description": cls.description,
                "license": cls.license,
                "runtime": (
                    self.backend.runtime if name == self.backend.name else cls.runtime
                ),
                "default_model": cls.default_model,
                "capabilities": asdict(cls.capabilities),
                "languages": list(cls.languages),
            }
            for name, cls in BACKENDS.items()
        }
        diarizers = {
            name: {
                "description": cls.description,
                "license": cls.license,
                "runtime": cls.runtime,
                "default_model": cls.default_model,
            }
            for name, cls in DIARIZERS.items()
        }
        self.reply(
            pid,
            "components",
            components={"backend": backends, "diarizer": diarizers},
        )

    # -----------------------------------------------------------------------
    # Jobs (worker thread)
    # -----------------------------------------------------------------------

    def _run_job(self, job: Job) -> None:
        assert isinstance(job, _STTBatchJob)
        if self._load_error is not None:
            self.jobs.fail(job, f"model failed to load: {self._load_error}")
            return
        self.set_state(STTBatchState.TRANSCRIBING)
        started = time.monotonic()
        try:
            info = decode.probe(job.path)
            self.jobs.send(
                job,
                "job_started",
                backend=self.backend.name,
                duration_s=info.duration_s,
            )
            audio = decode.decode_file(
                job.path,
                job.cancel_event,
                lambda done, total: self.jobs.progress(job, "decoding", done, total),
                info,
            )
            if audio is None or job.cancelled:
                return
            duration = audio.duration_s
            warnings = list(audio.warnings)
            ctx = _JobContext(self, job)
            backend_ctx: JobContext = ctx
            if job.diarize and not self.backend.capabilities.diarization:
                self.jobs.progress(job, "diarizing", 0.0, duration)
                turns = run_diarization(
                    self.config.diarizer,
                    self.config.diarizer_kwargs,
                    audio.samples,
                    job.num_speakers,
                    job.cancel_event,
                )
                if turns is None or job.cancelled:
                    return
                self.jobs.progress(job, "diarizing", duration, duration)
                if not turns:
                    warnings.append(
                        "no speakers were found by the diarizer; "
                        "segments have no speaker"
                    )
                backend_ctx = _DiarizedContext(ctx, turns)
            self.jobs.progress(job, "transcribing", 0.0, duration)
            self.backend.transcribe(
                audio.samples,
                duration,
                TranscribeOptions(
                    language=job.language,
                    diarize=job.diarize,
                    num_speakers=job.num_speakers,
                    vocabulary=job.vocabulary,
                ),
                backend_ctx,
            )
            if job.cancelled:
                return
            ctx.finish()
            self.jobs.progress(job, "writing", duration, duration)
            if ctx.segments:
                paths = job.paths
            else:
                paths = {"json": job.paths["json"]}
                warnings.append("no speech was found; only the json file was written")
            doc = formats.build_document(
                source=os.path.abspath(job.path),
                duration_s=duration,
                backend=self.backend.name,
                model=self.backend.model,
                language=ctx.job_language,
                speakers=ctx.speakers,
                segments=ctx.segments,
                failed=ctx.failures,
            )
            if not self._write(job, doc, paths):
                return
            seconds = time.monotonic() - started
            self.jobs.done(
                job,
                paths,
                {
                    "duration_s": duration,
                    "n_segments": len(ctx.segments),
                    "language": ctx.job_language,
                    "speakers": ctx.speakers,
                    "failed": ctx.failures,
                    "warnings": warnings,
                },
                seconds=seconds,
                rtf=seconds / duration if duration else None,
            )
        finally:
            if self._load_error is None:
                self.set_state(STTBatchState.IDLE)

    @staticmethod
    def _write(job: _STTBatchJob, doc: dict, paths: dict[str, str]) -> bool:
        """Write each file of *paths*; False if the job was cancelled first.

        Each file is created exclusively, and its path added to
        ``job.outputs`` as soon as it exists, so the queue removes it if the
        job fails or is cancelled. A file that already exists at a path fails
        the job with ``JobFailed`` and is never touched.
        """
        for name, path in paths.items():
            if job.cancelled:
                return False
            text = formats.render(doc, name)
            os.makedirs(os.path.dirname(path), exist_ok=True)
            try:
                with open(path, "x", encoding="utf-8") as f:
                    job.outputs.append(path)
                    f.write(text)
            except FileExistsError:
                raise JobFailed(f"the output file '{path}' already exists") from None
        return not job.cancelled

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


def _supported(code: str, languages: tuple[str, ...]) -> bool:
    """Whether *code*, or its first subtag, is in *languages* (empty: any)."""
    if not languages:
        return True
    known = {lang.lower() for lang in languages}
    code = code.lower()
    return code in known or code.split("-")[0] in known


class _JobContext(JobContext):
    """Checks each segment the backend sends, numbers it and sends it.

    The first thing the backend sends that the server cannot use fails the
    job: it is raised to the backend and raised again by :meth:`finish`, in
    case the backend caught it.
    """

    def __init__(self, server: STTBatchServer, job: _STTBatchJob):
        self.cancel_event = job.cancel_event
        self._server = server
        self._job = job
        self._capabilities = server.backend.capabilities
        self._failure: _JobFailed | None = None
        self._last_start: float | None = None
        self._speaker_ids: dict[str, str] = {}
        self.detected: str | None = None
        #: The segments sent, as the JSON document holds them.
        self.segments: list[dict] = []
        self.failures: list[dict] = []
        self.speakers: list[dict] = []

    @property
    def job_language(self) -> str | None:
        return self._job.language or self.detected

    # --- the backend's calls ---

    def progress(self, done_s: float, total_s: float | None) -> None:
        if not self._accepting():
            return
        self._server.jobs.progress(
            self._job,
            "transcribing",
            float(done_s),
            None if total_s is None else float(total_s),
        )

    def segment(self, seg: Segment) -> None:
        if not self._accepting():
            return
        start, end = float(seg.start), float(seg.end)
        if start < 0:
            self._fail(f"a segment starts at {start}, before the file")
        if end < start:
            self._fail(f"a segment ends ({end}) before it starts ({start})")
        if self._last_start is not None and start < self._last_start:
            self._fail(
                f"a segment starts at {start}, before the last one ({self._last_start})"
            )
        if not seg.words:
            self._fail(f"the segment at {start} has no word times")
        words = []
        for w in seg.words:
            w_start, w_end = float(w.start), float(w.end)
            if w_end < w_start:
                self._fail(
                    f"the word {w.word!r} ends ({w_end}) before it starts ({w_start})"
                )
            conf = (
                None
                if not self._capabilities.confidence or w.confidence is None
                else float(w.confidence)
            )
            words.append(
                {
                    "word": str(w.word),
                    "start": w_start,
                    "end": w_end,
                    "confidence": conf,
                }
            )
        self._last_start = start
        row = {
            "id": len(self.segments),
            "start": start,
            "end": end,
            "text": str(seg.text),
            "language": seg.language or self.job_language,
            "speaker": self._speaker(seg.speaker),
            "words": words,
        }
        self.segments.append(row)
        self._server.jobs.send(self._job, "segment", **row)

    def failed(self, start: float, end: float, message: str) -> None:
        if not self._accepting():
            return
        self.failures.append(
            {"start": float(start), "end": float(end), "message": str(message)}
        )

    def language(self, code: str) -> None:
        if self._accepting():
            self.detected = str(code)

    # --- what the server adds ---

    def finish(self) -> None:
        """Raise the failure the backend was told about, or that every span failed."""
        if self._failure is not None:
            raise self._failure
        if self.failures and not self.segments:
            raise _JobFailed(
                "every span of the file failed to transcribe: "
                f"{self.failures[0]['message']}"
            )

    def _accepting(self) -> bool:
        """False once the job is cancelled or has failed."""
        return not self._job.cancelled and self._failure is None

    def _fail(self, message: str) -> None:
        self._failure = _JobFailed(f"the backend sent invalid output: {message}")
        raise self._failure

    def _speaker(self, label: str | None) -> str | None:
        """The id (``S1``, ...) of the backend's *label*; None without diarize."""
        if not self._job.diarize or label is None:
            return None
        label = str(label)
        if label not in self._speaker_ids:
            n = len(self._speaker_ids) + 1
            self._speaker_ids[label] = f"S{n}"
            self.speakers.append({"id": f"S{n}", "name": f"Speaker {n}"})
        return self._speaker_ids[label]


class _DiarizedContext(JobContext):
    """Gives each segment the diarizer's speakers, then hands it on.

    A segment is split where the speaker changes
    (:func:`~named_pipes.stt_batch.diarize.assign_speakers`).
    """

    def __init__(self, inner: _JobContext, turns: list[Turn]):
        self.cancel_event = inner.cancel_event
        self._inner = inner
        self._turns = turns

    def progress(self, done_s: float, total_s: float | None) -> None:
        self._inner.progress(done_s, total_s)

    def segment(self, seg: Segment) -> None:
        for piece in assign_speakers(seg, self._turns):
            self._inner.segment(piece)

    def failed(self, start: float, end: float, message: str) -> None:
        self._inner.failed(start, end, message)

    def language(self, code: str) -> None:
        self._inner.language(code)
