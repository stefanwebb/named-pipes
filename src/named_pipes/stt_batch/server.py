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

align
    Queue the file at an absolute ``path`` with its script (``text`` or
    ``text_path``), to put times on the words the caller already has. The
    job's events and files are ``transcribe``'s; its segments are sentences.

detect_speech
    Queue the file at an absolute ``path`` to find where there is speech,
    with a voice activity detector and no transcription. The spans come in
    the job's ``job_done``; no file is written.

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

A job with ``spans`` transcribes only those stretches of the file, each on
its own (:class:`_SpanContext`), whatever the backend.

A backend that does not time words (``Capabilities.word_times``) sends
segments of text only. The server then times each one's words with the
configured aligner, as it comes, and cuts it into sentences; the aligner is
the child process described next.

An ``align`` job runs the configured aligner (``STTBatchConfig.aligner``) in
a child process (:class:`~named_pipes.stt.aligner_process.SubprocessAligner`),
created for the job and stopped when it ends. A file longer than the aligner
takes in one call is first transcribed by the backend, cut in the pauses it
heard, and the script shared among the pieces
(:mod:`named_pipes.stt_batch.aligning`); then each piece is aligned (stage
``aligning``).
"""

import logging
import math
import os
import sys
import time
import uuid
from collections.abc import Callable
from dataclasses import asdict, dataclass, field, replace
from enum import Enum
from pathlib import Path

from pydantic import BaseModel, Field, PrivateAttr, field_validator, model_validator

from named_pipes import models
from named_pipes.errors import UnlistedModelError
from named_pipes.paths import job_output_dir
from named_pipes.stt.align.batch import distribute_words, speech_probs
from named_pipes.stt.pipeline import registry
from named_pipes.stt.pipeline.base import VAD
from named_pipes.stt_batch import aligning, decode, formats, render
from named_pipes.stt_batch.aligning import LANGUAGE_CODE, AlignerHandle, AlignerInfo
from named_pipes.stt_batch.backends import (
    BACKENDS,
    JobContext,
    Segment,
    STTBatchBackend,
    TranscribeOptions,
    Word,
    create_backend,
)
from named_pipes.stt_batch.diarize import (
    DIARIZERS,
    Turn,
    assign_speakers,
    run_diarization,
)
from named_pipes.stt_batch.pieces import speech_spans
from named_pipes.tools.jobs import Job, JobFailed, JobQueue
from named_pipes.tools.model_server import ModelServer, ModelWorker

log = logging.getLogger(__name__)

__all__ = ["STTBatchConfig", "STTBatchServer", "STTBatchState"]

#: The largest ``text_path`` file ``align`` reads.
MAX_TEXT_BYTES = 10 * 1024 * 1024
#: How far past the end of the file a span may end, in seconds: the lengths a
#: container and its audio track give differ a little.
SPAN_END_SLACK_S = 0.1
#: ``detect_speech``'s settings: their default, and the least and most allowed.
DETECT_SETTINGS: dict[str, tuple[float, float, float]] = {
    "threshold": (0.5, 0.0, 1.0),
    "min_silence_ms": (300, 0, math.inf),
    "min_speech_ms": (100, 0, math.inf),
    "pad_ms": (100, 0, math.inf),
}
#: Seconds one aligner call may take, the model's load included.
ALIGN_TIMEOUT_S = 600.0


class STTBatchState(Enum):
    LOADING = "loading"
    IDLE = "idle"
    TRANSCRIBING = "transcribing"
    ERROR = "error"


def _default_backend() -> str:
    """mlx_audio on macOS (its default model is Cohere Transcribe), the stub elsewhere."""
    return "mlx_audio" if sys.platform == "darwin" else "stub"


class STTBatchConfig(BaseModel):
    name: str = "stt-batch"
    backend: str = Field(default_factory=_default_backend)
    model: str | None = None
    backend_kwargs: dict = Field(default_factory=dict)
    #: Labels speakers for a backend without diarization (``diarize.DIARIZERS``).
    diarizer: str = "pyannote"
    diarizer_kwargs: dict = Field(default_factory=dict)
    #: The forced aligner of ``align`` jobs (``registry.names("aligner")``).
    aligner: str = "qwen3"
    #: Where files go when a request names no ``out_dir``. Unset: a folder
    #: per job beside the server's pipe (``paths.job_output_dir``).
    out_dir: str | None = None
    #: Load a backend model, or a diarizer model, the model registry does not list.
    allow_unvetted: bool = False
    #: The model's entry in the model registry; None for an unlisted model.
    _entry: models.Entry | None = PrivateAttr(default=None)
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

    @field_validator("aligner")
    @classmethod
    def _known_aligner(cls, value: str) -> str:
        known = registry.names("aligner")
        if value not in known:
            raise ValueError(
                f"unknown aligner {value!r}; known aligners: {', '.join(known)}"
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
        # stt-batch runs offline models: a recognizer the registry lists for
        # the streaming server alone is refused, whatever else is allowed.
        if self.model is not None:
            streaming = models.find("stt", "asr", self.model)
            if streaming is not None and not models.find(
                "stt-batch", "model", self.model
            ):
                raise UnlistedModelError(
                    f"{self.model!r} is a streaming recognizer "
                    f"([{streaming.key}]): stt-batch runs offline models only. "
                    "Use the stt server for it."
                )
        # Only what the model registry lists, unless allowed.
        entry = models.resolve(
            "stt-batch",
            "model",
            self.model,
            backend=self.backend,
            allow_unvetted=self.allow_unvetted,
        )
        build = self.backend_kwargs.get("build")
        if entry is not None and build not in (None, entry.subfolder):
            # Another build of the same repository: an entry of its own.
            entry = next(
                (
                    e
                    for e in models.entries("stt-batch", "model")
                    if e.model == entry.model
                    and e.subfolder == build
                    and e.loads_with(self.backend)
                ),
                None,
            )
            if entry is None and not (
                self.allow_unvetted or models.allow_unvetted_everywhere()
            ):
                raise UnlistedModelError(
                    f"the model registry lists no build {build!r} of "
                    f"{self.model!r}. To load it anyway, set allow_unvetted in "
                    "the server's config (cpipe --serve stt-batch --allow-unvetted)."
                )
        if entry is not None and self.model == entry.alias:
            self.model = entry.model  # an alias names what the backend loads
        self._entry = entry
        diarizer = models.get("stt-batch", "diarizer", self.diarizer)
        other = self.diarizer_kwargs.get("model")
        if (
            diarizer.source != "none"  # a stub has no weights to restrict
            and other is not None
            and other != diarizer.model
            and not (self.allow_unvetted or models.allow_unvetted_everywhere())
        ):
            raise UnlistedModelError(
                f"{other!r} is not the model the model registry lists for the "
                f"{self.diarizer} diarizer ({diarizer.model}). To load it "
                "anyway, set allow_unvetted in the server's config "
                "(cpipe --serve stt-batch --allow-unvetted)."
            )
        return self

    def backend_options(self) -> dict:
        """``backend_kwargs``, with the build the model's registry entry names."""
        options = dict(self.backend_kwargs)
        if self._entry is not None and self._entry.subfolder:
            options.setdefault("build", self._entry.subfolder)
        return options

    def registry_entries(self) -> dict[str, models.Entry | None]:
        """The model registry's entry for each thing this config loads.

        ``None`` for an unlisted model, loaded with ``allow_unvetted``.
        """
        diarizer = models.get("stt-batch", "diarizer", self.diarizer)
        other = self.diarizer_kwargs.get("model")
        return {
            "model": self._entry,
            "diarizer": diarizer
            if diarizer.source == "none" or other in (None, diarizer.model)
            else None,
            "aligner": models.find("stt", "aligner", self.aligner),
        }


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
    #: ``transcribe``, ``align`` or ``detect_speech``.
    kind: str = "transcribe"
    #: The stretches of the file to transcribe, in seconds; None for all of it.
    spans: list[tuple[float, float]] | None = None
    #: The settings of a ``detect_speech`` job, by name.
    detect: dict[str, float] = field(default_factory=dict)
    #: The script of an ``align`` job.
    text: str | None = None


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

    ``align`` command::

        {"pid": ..., "cmd": "align", "path": "/abs/talk.mp4",
         "text_path": "/abs/talk.txt", "language": "en"}

    Queued and answered as ``transcribe``; the words of its segments are the
    given text's, with the aligner's times. *aligner_factory(language)*
    replaces the aligner process and *aligner_info* the registry's
    description of ``STTBatchConfig.aligner``, e.g. in tests.

    ``detect_speech`` command::

        {"pid": ..., "cmd": "detect_speech", "path": "/abs/talk.mp4",
         "min_silence_ms": 300}

    Queued as ``transcribe``; ends with ``job_done`` whose ``result.spans``
    are ``[start, end]`` in seconds, ready to be a ``transcribe`` request's
    ``spans``.
    """

    kind = "stt-batch"
    registry_server = "stt-batch"
    loading_state = STTBatchState.LOADING
    ready_state = STTBatchState.IDLE
    error_state = STTBatchState.ERROR

    def __init__(
        self,
        config: STTBatchConfig | None = None,
        backend: STTBatchBackend | None = None,
        aligner_factory: Callable[[str | None], AlignerHandle] | None = None,
        aligner_info: AlignerInfo | None = None,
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
            config.backend, config.model, config.backend_options()
        )
        self._aligner_factory = aligner_factory or self._subprocess_aligner
        # Looked up at the first align request, so that a server that never
        # aligns never imports an aligner's module.
        self._aligner_info = aligner_info
        # One thread loads the model and runs every job, one at a time.
        self._worker = ModelWorker(
            f"{config.name}-model",
            self.backend.load,
            self._load_succeeded,
            self._load_failed,
        )
        self.jobs = JobQueue(self, self._worker)
        # Loaded on the worker thread by the first detect_speech job.
        self._vad: VAD | None = None

        # Registered before the model is there, so a job sent while it loads
        # waits its turn behind the load instead of being refused.
        self.jobs.register()
        self.handler("transcribe")(self._handle_transcribe)
        self.handler("align")(self._handle_align)
        self.handler("detect_speech")(self._handle_detect_speech)
        # Answered on the listener thread: never waits for the model or a job.
        self.handler("render")(self._handle_render)
        self.handler("list_components")(self._handle_list_components)

        self.set_state(STTBatchState.LOADING)
        # The diarizer and the aligner load only for a job that asks for them.
        self._announce_models(("model",))
        self._worker.start()

    def _list_interfaces(self) -> list[str]:
        return [*super()._list_interfaces(), "jobs", "models", "stt-batch"]

    def _models_in_use(self) -> dict[str, models.Entry | None]:
        return self.config.registry_entries()

    def _list_models(self) -> list[dict]:
        # The server's own entries, and the aligners it shares with the STT server.
        return [
            *super()._list_models(),
            *(e.to_dict() for e in models.entries("stt", "aligner")),
        ]

    def _get_config(self) -> dict:
        return {
            "backend": self.config.backend,
            "model": self.config.model,
            "backend_kwargs": self.config.backend_kwargs,
            "diarizer": self.config.diarizer,
            "diarizer_kwargs": self.config.diarizer_kwargs,
            "aligner": self.config.aligner,
            "out_dir": self.config.out_dir,
            "registry": self._registry_config(),
        }

    def _subprocess_aligner(self, language: str | None) -> AlignerHandle:
        from named_pipes.stt.aligner_process import SubprocessAligner

        return SubprocessAligner(
            aligner=self.config.aligner, language=language, timeout=ALIGN_TIMEOUT_S
        )

    def _aligner(self) -> AlignerInfo:
        """The configured aligner's description, looked up once."""
        if self._aligner_info is None:
            self._aligner_info = aligning.aligner_info(self.config.aligner)
        return self._aligner_info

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
        checked = self._check_input(msg, refuse)
        if checked is None:
            return
        path, out_dir = checked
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

        if not backend.capabilities.word_times:
            # Its words are timed by the aligner, which must be there.
            info = self._aligner()
            missing = aligning.missing_packages(info)
            if missing:
                refuse(
                    f"backend '{backend.name}' does not time words, and the "
                    f"'{info.name}' aligner that does needs {', '.join(missing)}, "
                    f"which is not installed: pip install {' '.join(missing)}"
                )
                return
            if (
                language is not None
                and info.languages is not None
                and not _supported(language, info.languages)
            ):
                refuse(
                    f"backend '{backend.name}' does not time words, and aligner "
                    f"'{info.name}' does not support language '{language}'; "
                    f"supported: {', '.join(info.languages)}"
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

        spans = msg.get("spans")
        if spans is not None:
            problem = _spans_problem(spans)
            if problem:
                refuse(problem)
                return
            if diarize and backend.capabilities.diarization:
                refuse(
                    f"backend '{backend.name}' labels speakers itself, afresh in "
                    "each span, so 'diarize' cannot be used with 'spans'"
                )
                return
            spans = [(float(start), float(end)) for start, end in spans]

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

        wanted = self._check_outputs(msg, refuse)
        if wanted is None:
            return
        job_id = uuid.uuid4().hex
        job = _STTBatchJob(
            job_id,
            pid,
            path,
            tag,
            language=language,
            diarize=diarize,
            num_speakers=num_speakers,
            vocabulary=vocabulary,
            spans=spans,
            paths=self._output_paths(job_id, path, out_dir, wanted),
        )
        self._queue(job, warnings, refuse)

    def _handle_detect_speech(self, msg: dict, pid: int | None):
        tag = self.request_tag(msg)

        def refuse(message: str) -> None:
            self.reply(pid, "error", message=message, **tag)

        if pid is None:
            return  # nobody to send the job's events to
        checked = self._check_input(msg, refuse)
        if checked is None:
            return
        detect = {}
        for name, (default, low, high) in DETECT_SETTINGS.items():
            value = msg.get(name, default)
            if not _is_number(value) or not low <= value <= high:
                most = "" if high == math.inf else f" and at most {high:g}"
                refuse(f"'{name}' must be a number of at least {low:g}{most}")
                return
            detect[name] = value
        job = _STTBatchJob(
            uuid.uuid4().hex,
            pid,
            checked[0],
            tag,
            kind="detect_speech",
            detect=detect,
        )
        self._queue(job, [], refuse)

    def _handle_align(self, msg: dict, pid: int | None):
        tag = self.request_tag(msg)

        def refuse(message: str) -> None:
            self.reply(pid, "error", message=message, **tag)

        if pid is None:
            return  # nobody to send the job's events to
        checked = self._check_input(msg, refuse)
        if checked is None:
            return
        path, out_dir = checked
        text = self._read_text(msg, refuse)
        if text is None:
            return

        info = self._aligner()
        language = msg.get("language")
        if language is not None:
            if not isinstance(language, str) or not LANGUAGE_CODE.match(language):
                refuse("'language' must be a language code such as 'en' or 'pt-BR'")
                return
            if info.languages is not None and not _supported(language, info.languages):
                refuse(
                    f"aligner '{info.name}' does not support language "
                    f"'{language}'; supported: {', '.join(info.languages)}"
                )
                return

        wanted = self._check_outputs(msg, refuse)
        if wanted is None:
            return
        missing = aligning.missing_packages(info)
        if missing:
            refuse(
                f"aligner '{info.name}' needs {', '.join(missing)}, which is not "
                f"installed: pip install {' '.join(missing)}"
            )
            return

        job_id = uuid.uuid4().hex
        job = _STTBatchJob(
            job_id,
            pid,
            path,
            tag,
            language=language,
            paths=self._output_paths(job_id, path, out_dir, wanted),
            kind="align",
            text=text,
        )
        self._queue(job, [], refuse)

    def _check_input(
        self, msg: dict, refuse: Callable[[str], None]
    ) -> tuple[str, str | None] | None:
        """The request's ``path`` and ``out_dir``; None once refused.

        Refused, too, after the model failed to load.
        """
        if self._load_error is not None:
            refuse(f"model failed to load: {self._load_error}")
            return None
        path = msg.get("path")
        if not isinstance(path, str) or not os.path.isabs(path):
            refuse(
                "'path' must be an absolute path: the server's working directory "
                "is not the client's"
            )
            return None
        if not os.path.isfile(path) or not os.access(path, os.R_OK):
            refuse(f"no readable file at '{path}'")
            return None
        out_dir = msg.get("out_dir")
        if out_dir is not None and (
            not isinstance(out_dir, str) or not os.path.isabs(out_dir)
        ):
            refuse("'out_dir' must be an absolute path")
            return None
        return path, out_dir

    @staticmethod
    def _read_text(msg: dict, refuse: Callable[[str], None]) -> str | None:
        """The script of an ``align`` request, read now; None once refused."""
        text = msg.get("text")
        text_path = msg.get("text_path")
        if text is not None and text_path is not None:
            refuse("give either 'text' or 'text_path', not both")
            return None
        if text is None and text_path is None:
            refuse("'align' needs the script: give 'text' or 'text_path'")
            return None
        if text is not None and not isinstance(text, str):
            refuse("'text' must be a string")
            return None
        if text_path is not None:
            if not isinstance(text_path, str) or not os.path.isabs(text_path):
                refuse(
                    "'text_path' must be an absolute path: the server's working "
                    "directory is not the client's"
                )
                return None
            if not os.path.isfile(text_path) or not os.access(text_path, os.R_OK):
                refuse(f"no readable file at '{text_path}'")
                return None
            try:
                with open(text_path, "rb") as f:
                    data = f.read(MAX_TEXT_BYTES + 1)
            except OSError:
                refuse(f"no readable file at '{text_path}'")
                return None
            if len(data) > MAX_TEXT_BYTES:
                refuse(f"the text file '{text_path}' is larger than 10 MB")
                return None
            try:
                text = data.decode("utf-8-sig")
            except UnicodeDecodeError:
                refuse(f"the text file '{text_path}' is not UTF-8")
                return None
        assert isinstance(text, str)
        if not text.split():
            refuse("the text has no words")
            return None
        return text

    @staticmethod
    def _check_outputs(msg: dict, refuse: Callable[[str], None]) -> list[str] | None:
        """The output names to write, ``json`` always among them; None once refused."""
        outputs = msg.get("outputs", list(formats.OUTPUTS))
        if not isinstance(outputs, list) or not all(
            isinstance(name, str) for name in outputs
        ):
            refuse("'outputs' must be a list of strings")
            return None
        unknown = [name for name in outputs if name not in formats.OUTPUTS]
        if unknown:
            refuse(f"unknown outputs {unknown}; valid: {', '.join(formats.OUTPUTS)}")
            return None
        return [name for name in formats.OUTPUTS if name == "json" or name in outputs]

    def _output_paths(
        self, job_id: str, path: str, out_dir: str | None, wanted: list[str]
    ) -> dict[str, str]:
        """The absolute path of each file of *wanted*, by output name."""
        folder = out_dir or self.config.out_dir or job_output_dir(self.name, job_id)
        stem = Path(path).stem
        return {
            name: os.path.abspath(os.path.join(folder, formats.file_name(stem, name)))
            for name in wanted
        }

    def _queue(
        self, job: _STTBatchJob, warnings: list[str], refuse: Callable[[str], None]
    ) -> None:
        """Queue *job* unless one of its files exists or is another job's.

        Every active job counts, whether ``transcribe`` or ``align``.
        """

        def free(active: list[Job]) -> str | None:
            in_use = {
                p
                for j in active
                if isinstance(j, _STTBatchJob)
                for p in j.paths.values()
            }
            for output in job.paths.values():
                if os.path.exists(output) or output in in_use:
                    return f"the output file '{output}' already exists or is in use"
            return None

        position = self.jobs.add(job, free)
        if isinstance(position, str):
            refuse(position)
            return
        self.reply(
            job.pid,
            "job_queued",
            job_id=job.job_id,
            position=position,
            warnings=warnings,
            **job.tag,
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
                # The loaded backend's own: they can depend on its model.
                "capabilities": asdict(
                    self.backend.capabilities
                    if name == self.backend.name
                    else cls.capabilities
                ),
                "languages": list(
                    self.backend.languages
                    if name == self.backend.name
                    else cls.languages
                ),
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
        if job.kind == "align":
            self._run_align(job)
        elif job.kind == "detect_speech":
            self._run_detect_speech(job)
        else:
            self._run_transcribe(job)

    def _run_transcribe(self, job: _STTBatchJob) -> None:
        self.set_state(STTBatchState.TRANSCRIBING)
        started = time.monotonic()
        aligned: _AlignedContext | None = None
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
            for start, end in job.spans or ():
                if end > duration + SPAN_END_SLACK_S:
                    raise JobFailed(
                        f"the span [{start:g}, {end:g}] ends after the file, "
                        f"which is {duration:g} s long"
                    )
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
            if not self.backend.capabilities.word_times:
                # Timed before the speakers are assigned, which goes by word.
                aligned = _AlignedContext(backend_ctx, self, job, audio.samples)
                backend_ctx = aligned
            self.jobs.progress(job, "transcribing", 0.0, duration)
            options = TranscribeOptions(
                language=job.language,
                diarize=job.diarize,
                num_speakers=job.num_speakers,
                vocabulary=job.vocabulary,
            )
            if job.spans is None:
                self.backend.transcribe(audio.samples, duration, options, backend_ctx)
            else:
                span_ctx = _SpanContext(backend_ctx, duration)
                for start, end in job.spans:
                    if job.cancelled:
                        return
                    lo = round(start * decode.SAMPLE_RATE)
                    samples = audio.samples[lo : round(end * decode.SAMPLE_RATE)]
                    if not len(samples):
                        continue
                    length = len(samples) / decode.SAMPLE_RATE
                    span_ctx.enter(lo / decode.SAMPLE_RATE, length)
                    self.backend.transcribe(samples, length, options, span_ctx)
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
            if aligned is not None:
                aligned.stop()
            if self._load_error is None:
                self.set_state(STTBatchState.IDLE)

    def _run_align(self, job: _STTBatchJob) -> None:
        assert job.text is not None
        self.set_state(STTBatchState.TRANSCRIBING)
        started = time.monotonic()
        handle: AlignerHandle | None = None
        try:
            info = self._aligner()
            probe = decode.probe(job.path)
            self.jobs.send(
                job, "job_started", backend=info.name, duration_s=probe.duration_s
            )
            audio = decode.decode_file(
                job.path,
                job.cancel_event,
                lambda done, total: self.jobs.progress(job, "decoding", done, total),
                probe,
            )
            if audio is None or job.cancelled:
                return
            duration = audio.duration_s
            warnings = list(audio.warnings)

            limit = info.max_audio_s
            pieces = [(0.0, duration)]
            shares = [job.text]
            if limit is not None and duration > limit:
                ctx = _JobContext(self, job, send=False)
                self.jobs.progress(job, "transcribing", 0.0, duration)
                self.backend.transcribe(
                    audio.samples,
                    duration,
                    TranscribeOptions(language=job.language, diarize=False),
                    ctx,
                )
                if job.cancelled:
                    return
                ctx.finish()
                heard = [
                    (w["word"], w["start"], w["end"])
                    for seg in ctx.segments
                    for w in seg["words"]
                ]
                if not heard:
                    raise JobFailed(
                        "the backend heard no speech, so the text cannot be "
                        f"divided among the pieces of a file longer than {limit:g} s"
                    )
                pieces = aligning.plan_cuts(
                    duration, limit, [(s["start"], s["end"]) for s in ctx.segments]
                )
                shares = distribute_words(job.text, aligning.hypotheses(pieces, heard))

            segments: list[dict] = []
            failed: list[dict] = []
            n_aligned = 0
            self.jobs.progress(job, "aligning", 0.0, duration)
            for (start, end), share in zip(pieces, shares, strict=True):
                if job.cancelled:
                    return
                tokens = share.split()
                if tokens:
                    n_aligned += 1
                    if handle is None:
                        handle = self._aligner_factory(job.language)
                    lo = int(round(start * decode.SAMPLE_RATE))
                    hi = int(round(end * decode.SAMPLE_RATE))
                    try:
                        timings = handle.align(audio.samples[lo:hi], share)
                        words = aligning.place_words(tokens, timings, start, end)
                    except Exception as exc:
                        log.warning("%s: a piece failed to align: %s", self.name, exc)
                        failed.append({"start": start, "end": end, "message": str(exc)})
                    else:
                        for sentence in aligning.sentences(words):
                            row = {
                                "id": len(segments),
                                "start": sentence[0]["start"],
                                "end": sentence[-1]["end"],
                                "text": " ".join(w["word"] for w in sentence),
                                "language": job.language,
                                "speaker": None,
                                "words": sentence,
                            }
                            segments.append(row)
                            self.jobs.send(job, "segment", **row)
                self.jobs.progress(job, "aligning", end, duration)
            if job.cancelled:
                return
            if failed and len(failed) == n_aligned:
                raise JobFailed(
                    f"every piece of the file failed to align: {failed[0]['message']}"
                )

            self.jobs.progress(job, "writing", duration, duration)
            if segments:
                paths = job.paths
            else:
                paths = {"json": job.paths["json"]}
                warnings.append(
                    "no words could be aligned; only the json file was written"
                )
            doc = formats.build_document(
                source=os.path.abspath(job.path),
                duration_s=duration,
                backend=info.name,
                model=info.model,
                language=job.language,
                speakers=[],
                segments=segments,
                failed=failed,
            )
            if not self._write(job, doc, paths):
                return
            seconds = time.monotonic() - started
            self.jobs.done(
                job,
                paths,
                {
                    "duration_s": duration,
                    "n_segments": len(segments),
                    "language": job.language,
                    "speakers": [],
                    "failed": failed,
                    "warnings": warnings,
                },
                seconds=seconds,
                rtf=seconds / duration if duration else None,
            )
        finally:
            if handle is not None:
                handle.stop()
            if self._load_error is None:
                self.set_state(STTBatchState.IDLE)

    def _run_detect_speech(self, job: _STTBatchJob) -> None:
        self.set_state(STTBatchState.TRANSCRIBING)
        started = time.monotonic()
        try:
            info = decode.probe(job.path)
            vad_name = str(self.config.backend_kwargs.get("vad", "silero"))
            self.jobs.send(
                job, "job_started", backend=vad_name, duration_s=info.duration_s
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
            self.jobs.progress(job, "detecting", 0.0, duration)
            if self._vad is None:
                vad = registry.build("vad", vad_name)
                vad.load()
                self._vad = vad
            found = speech_spans(
                speech_probs(self._vad, audio.samples),
                self._vad.frame_samples,
                len(audio.samples),
                **job.detect,
            )
            spans = [
                [
                    round(start / decode.SAMPLE_RATE, 3),
                    round(end / decode.SAMPLE_RATE, 3),
                ]
                for start, end in found
            ]
            self.jobs.progress(job, "detecting", duration, duration)
            warnings = list(audio.warnings)
            if not spans:
                warnings.append("no speech was found")
            seconds = time.monotonic() - started
            self.jobs.done(
                job,
                {},
                {
                    "duration_s": duration,
                    "spans": spans,
                    "speech_s": round(sum(end - start for start, end in spans), 3),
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


def _is_number(value: object) -> bool:
    """Whether *value* is a finite JSON number (``true`` is not one)."""
    return (
        isinstance(value, int | float)
        and not isinstance(value, bool)
        and math.isfinite(value)
    )


def _spans_problem(spans: object) -> str | None:
    """Why *spans* cannot be a request's ``spans``; None if they can."""
    if not isinstance(spans, list) or not spans:
        return "'spans' must be a non-empty list of [start, end] pairs, in seconds"
    last_end = 0.0
    for i, span in enumerate(spans):
        if (
            not isinstance(span, list)
            or len(span) != 2
            or not all(_is_number(t) for t in span)
        ):
            return f"spans[{i}] must be [start, end], two numbers of seconds"
        start, end = span
        if start < 0 or end <= start:
            return f"spans[{i}] must start at 0 or later and end after it starts"
        if start < last_end:
            return (
                f"spans[{i}] starts before the one before it ends: spans must be "
                "in time order and must not overlap"
            )
        last_end = end
    return None


class _JobContext(JobContext):
    """Checks each segment the backend sends, numbers it and sends it.

    The first thing the backend sends that the server cannot use fails the
    job: it is raised to the backend and raised again by :meth:`finish`, in
    case the backend caught it.

    With *send* false (an ``align`` job's long file), segments are checked
    and kept but not sent, and failed spans are ignored.
    """

    def __init__(self, server: STTBatchServer, job: _STTBatchJob, send: bool = True):
        self.cancel_event = job.cancel_event
        self._server = server
        self._job = job
        self._send = send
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
        if self._send:
            self._server.jobs.send(self._job, "segment", **row)

    def failed(self, start: float, end: float, message: str) -> None:
        if not self._send or not self._accepting():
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


class _AlignedContext(JobContext):
    """Times the words of segments that come with none, then hands them on.

    For a backend without the ``word_times`` capability. A segment's text is
    aligned to its stretch of the audio by the configured aligner, in a
    child process started at the first such segment, and cut into sentences.
    A segment the aligner fails on is reported as a failed span.
    """

    def __init__(
        self,
        inner: JobContext,
        server: STTBatchServer,
        job: _STTBatchJob,
        samples,
    ):
        self.cancel_event = inner.cancel_event
        self._inner = inner
        self._server = server
        self._job = job
        self._samples = samples
        self._info = server._aligner()
        self._handle: AlignerHandle | None = None
        self._detected: str | None = None

    def progress(self, done_s: float, total_s: float | None) -> None:
        self._inner.progress(done_s, total_s)

    def failed(self, start: float, end: float, message: str) -> None:
        self._inner.failed(start, end, message)

    def language(self, code: str) -> None:
        self._detected = str(code)
        self._inner.language(code)

    def segment(self, seg: Segment) -> None:
        if seg.words:
            self._inner.segment(seg)
            return
        tokens = seg.text.split()
        if not tokens or self.cancel_event.is_set():
            return
        start, end = float(seg.start), float(seg.end)
        limit = self._info.max_audio_s
        if limit is not None and end - start > limit:
            self._inner.failed(
                start,
                end,
                f"the words could not be timed: {end - start:.0f} s is more than "
                f"aligner '{self._info.name}' takes at once ({limit:g} s)",
            )
            return
        try:
            if self._handle is None:
                self._handle = self._server._aligner_factory(self._language(seg))
            lo = int(round(start * decode.SAMPLE_RATE))
            hi = int(round(end * decode.SAMPLE_RATE))
            timings = self._handle.align(self._samples[lo:hi], seg.text)
            words = aligning.place_words(tokens, timings, start, end)
        except Exception as exc:
            if self.cancel_event.is_set():
                return
            log.warning(
                "%s: a segment's words could not be timed: %s", self._server.name, exc
            )
            self._inner.failed(start, end, f"the words could not be timed: {exc}")
            return
        for sentence in aligning.sentences(words):
            self._inner.segment(
                Segment(
                    sentence[0]["start"],
                    sentence[-1]["end"],
                    " ".join(w["word"] for w in sentence),
                    [Word(w["word"], w["start"], w["end"]) for w in sentence],
                    seg.speaker,
                    seg.language,
                )
            )

    def _language(self, seg: Segment) -> str | None:
        """The language to tell the aligner: one it supports, else its own choice."""
        language = self._job.language or seg.language or self._detected
        known = self._info.languages
        if language is None or known is None or _supported(language, known):
            return language
        return None

    def stop(self) -> None:
        if self._handle is not None:
            self._handle.stop()
            self._handle = None


class _SpanContext(JobContext):
    """Puts what the backend finds in one span of the file into file time.

    The backend is given each span as if it were a whole file. Times are
    kept inside the span, so a client can tell which one a segment is from.
    """

    def __init__(self, inner: JobContext, duration_s: float):
        self.cancel_event = inner.cancel_event
        self._inner = inner
        self._duration_s = duration_s
        self._start = 0.0
        self._end = 0.0
        self._told_language = False

    def enter(self, start: float, length: float) -> None:
        """What comes next is from the span of *length* seconds at *start*."""
        self._start, self._end = start, start + length

    def _at(self, t: float) -> float:
        return min(max(float(t) + self._start, self._start), self._end)

    def progress(self, done_s: float, total_s: float | None) -> None:
        self._inner.progress(self._at(done_s), self._duration_s)

    def segment(self, seg: Segment) -> None:
        self._inner.segment(
            replace(
                seg,
                start=self._at(seg.start),
                end=self._at(seg.end),
                words=[
                    replace(w, start=self._at(w.start), end=self._at(w.end))
                    for w in seg.words
                ],
            )
        )

    def failed(self, start: float, end: float, message: str) -> None:
        self._inner.failed(self._at(start), self._at(end), message)

    def language(self, code: str) -> None:
        # The first span's, as a backend tells a whole file's language once.
        if not self._told_language:
            self._told_language = True
            self._inner.language(code)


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
