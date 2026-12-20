"""
© 2025–2026, Stefan Webb. Some Rights Reserved.

Except where otherwise noted, this work is licensed under a
Creative Commons Attribution-ShareAlike 4.0 International License
https://creativecommons.org/licenses/by-sa/4.0/deed.en

Speaker labels for backends that cannot tell speakers apart.

The server runs a diarizer (pyannote by default) on the whole decoded file
before the backend transcribes it, in a ``spawn`` child that ends before
transcription starts, so none of PyTorch's memory stays in the server. Each
word the backend sends then gets the speaker whose turn it falls in
(:func:`assign_speakers`), and segments are split where the speaker changes.

This module imports no model runtime at module scope: the server only checks
that a diarizer is installed (:meth:`DiarizerSpec.available`), and the child
builds it.
"""

import dataclasses
import importlib.util
import json
import multiprocessing as mp
import os
import queue
import re
import tempfile
import threading
import time
from dataclasses import dataclass
from typing import Any

import numpy as np

from named_pipes import models
from named_pipes.stt.pipeline.base import SAMPLE_RATE
from named_pipes.stt_batch.backends import Segment, Word
from named_pipes.tools.jobs import JobFailed

__all__ = [
    "DIARIZERS",
    "DiarizerAccessError",
    "DiarizerSpec",
    "Turn",
    "assign_speakers",
    "run_diarization",
    "scrub",
]

#: How long the parent waits on the child's answer between cancel checks.
_POLL_S = 0.2
#: How long a terminated child has to exit before it is killed.
_GRACE_S = 2.0

PYANNOTE_MODEL = "pyannote/speaker-diarization-community-1"


@dataclass(frozen=True)
class Turn:
    """One speaker's turn, in seconds from the start of the file."""

    start: float
    end: float
    speaker: str


class DiarizerAccessError(Exception):
    """The model could not be loaded: its terms are not accepted or no login."""

    def __init__(self, model: str):
        super().__init__(model)
        self.model = model


class DiarizerSpec:
    """A diarizer: what it is, whether it is installed, and how to build it."""

    name: str
    description: str
    license: str
    runtime: str
    default_model: str | None = None
    #: The package :meth:`available` looks for, named in the refusal.
    package: str | None = None

    @classmethod
    def available(cls) -> bool:
        """Whether it can run, without importing its runtime."""
        return True

    @classmethod
    def build(cls, options: dict) -> Any:
        """The diarizer, with ``diarize(audio, num_speakers) -> list[Turn]``.

        Called in the child process only.
        """
        raise NotImplementedError


class PyannoteDiarizer(DiarizerSpec):
    """pyannote.audio's speaker diarization pipeline.

    Options (``STTBatchConfig.diarizer_kwargs``): ``model`` (default
    ``pyannote/speaker-diarization-community-1``) and ``device`` (default
    ``cpu``).
    """

    name = "pyannote"
    description = (
        "pyannote.audio speaker diarization (speaker-diarization-community-1); "
        "gated on Hugging Face."
    )
    license = "CC-BY-4.0 weights (gated on Hugging Face); pyannote.audio MIT"
    runtime = "torch"
    default_model = PYANNOTE_MODEL
    package = "pyannote.audio"

    @classmethod
    def available(cls) -> bool:
        try:
            return importlib.util.find_spec("pyannote.audio") is not None
        except (ModuleNotFoundError, ValueError):
            return False

    @classmethod
    def build(cls, options: dict) -> Any:
        return _Pyannote(
            options.get("model") or cls.default_model, options.get("device", "cpu")
        )


class _Pyannote:
    def __init__(self, model: str, device: str):
        import torch
        from pyannote.audio import Pipeline

        try:
            from huggingface_hub.errors import (
                GatedRepoError,
                HfHubHTTPError,
                RepositoryNotFoundError,
            )
        except ImportError:  # older huggingface_hub
            from huggingface_hub.utils import (
                GatedRepoError,
                HfHubHTTPError,
                RepositoryNotFoundError,
            )

        try:
            # A model the registry lists is always the revision it pins.
            pipeline = Pipeline.from_pretrained(model, **models.pin(model))
        except (GatedRepoError, RepositoryNotFoundError):
            raise DiarizerAccessError(model) from None
        except HfHubHTTPError as exc:
            status = getattr(exc.response, "status_code", None)
            if status in (401, 403):
                raise DiarizerAccessError(model) from None
            raise
        if pipeline is None:  # pyannote's answer to a gated model without access
            raise DiarizerAccessError(model)
        pipeline.to(torch.device(device))
        self._torch = torch
        self._pipeline = pipeline

    def diarize(self, audio: np.ndarray, num_speakers: int | None) -> list[Turn]:
        waveform = self._torch.from_numpy(np.ascontiguousarray(audio))[None]
        output = self._pipeline(
            {"waveform": waveform, "sample_rate": SAMPLE_RATE},
            num_speakers=num_speakers,
        )
        return [
            Turn(float(seg.start), float(seg.end), str(label))
            for seg, _, label in output.exclusive_speaker_diarization.itertracks(
                yield_label=True
            )
        ]


#: The stub's default turns: the stub backend's conversation.
STUB_TURNS = [[0.0, 1.5, "A"], [1.5, 3.0, "B"], [3.0, 4.5, "A"], [4.5, 6.0, "B"]]


class StubDiarizer(DiarizerSpec):
    """Fixed turns, for tests; runs in a child process like pyannote.

    Options: ``turns`` (``[[start, end, label], ...]``), ``delay_s``,
    ``fail`` (a message to raise), ``fail_access`` (report an access
    failure for ``model``), ``record`` (an absolute path the child writes
    ``{"pid", "num_speakers"}`` to as JSON, first thing).
    """

    name = "stub"
    description = "Fixed speaker turns for tests; ignores the audio."
    license = "Apache-2.0"
    runtime = "python"

    @classmethod
    def build(cls, options: dict) -> Any:
        return _Stub(options)


class _Stub:
    def __init__(self, options: dict):
        self._options = options

    def diarize(self, audio: np.ndarray, num_speakers: int | None) -> list[Turn]:
        options = self._options
        record = options.get("record")
        if record:
            with open(record, "w", encoding="utf-8") as f:
                json.dump({"pid": os.getpid(), "num_speakers": num_speakers}, f)
        time.sleep(float(options.get("delay_s", 0)))
        if options.get("fail_access"):
            raise DiarizerAccessError(options.get("model") or "example/stub-diarizer")
        if options.get("fail"):
            raise RuntimeError(str(options["fail"]))
        turns = options.get("turns", STUB_TURNS)
        return [Turn(float(s), float(e), str(label)) for s, e, label in turns]


DIARIZERS: dict[str, type[DiarizerSpec]] = {
    "pyannote": PyannoteDiarizer,
    "stub": StubDiarizer,
}


# ---------------------------------------------------------------------------
# Token hygiene
# ---------------------------------------------------------------------------

_TOKEN = re.compile(r"hf_[A-Za-z0-9]{10,}")
_TOKEN_VARS = ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "HUGGINGFACE_HUB_TOKEN")


def scrub(text: str) -> str:
    """*text* with every Hugging Face token in it replaced by ``[redacted]``."""
    for var in _TOKEN_VARS:
        value = os.environ.get(var)
        if value:
            text = text.replace(value, "[redacted]")
    return _TOKEN.sub("[redacted]", text)


# ---------------------------------------------------------------------------
# The child process
# ---------------------------------------------------------------------------


def _child_main(
    name: str,
    options: dict,
    audio_path: str,
    num_speakers: int | None,
    result_queue: Any,
) -> None:
    """Diarize the samples at *audio_path*; put one answer on *result_queue*."""
    try:
        audio = np.load(audio_path)
        diarizer = DIARIZERS[name].build(options)
        turns = diarizer.diarize(audio, num_speakers)
        result_queue.put(("ok", [(t.start, t.end, t.speaker) for t in turns]))
    except DiarizerAccessError as exc:
        result_queue.put(("access", exc.model))
    except Exception as exc:
        result_queue.put(("err", str(exc) or type(exc).__name__))


def _access_message(model: str) -> str:
    return (
        f"cannot load the diarization model '{model}': accept its terms at "
        f"https://huggingface.co/{model} with your Hugging Face account, then "
        "log in with `hf auth login` (or set the HF_TOKEN environment variable) "
        "and run the job again"
    )


def _stop(proc: Any) -> None:
    """Terminate *proc*, join it, and kill it if it does not exit."""
    proc.terminate()
    proc.join(_GRACE_S)
    if proc.is_alive():
        proc.kill()
        proc.join()


def run_diarization(
    name: str,
    options: dict,
    audio: np.ndarray,
    num_speakers: int | None,
    cancel_event: threading.Event,
) -> list[Turn] | None:
    """The speaker turns in *audio*, found by diarizer *name* in a child.

    Sorted by start, without empty turns. ``None`` if *cancel_event* was set:
    the child has been ended. The child has exited by the time this
    returns. Raises ``JobFailed`` if the diarizer fails.
    """
    fd, audio_path = tempfile.mkstemp(prefix="named-pipes-diarize-", suffix=".npy")
    try:
        with os.fdopen(fd, "wb") as f:
            np.save(f, np.asarray(audio, dtype=np.float32))
        ctx = mp.get_context("spawn")
        results = ctx.Queue()
        proc = ctx.Process(
            target=_child_main,
            args=(name, dict(options), audio_path, num_speakers, results),
            name="stt-batch-diarizer",
            daemon=True,
        )
        proc.start()
        result = None
        try:
            while True:
                if cancel_event.is_set():
                    _stop(proc)
                    return None
                try:
                    result = results.get(timeout=_POLL_S)
                    break
                except queue.Empty:
                    if not proc.is_alive():
                        # Its answer may still be on the way through the pipe.
                        try:
                            result = results.get(timeout=_POLL_S)
                        except queue.Empty:
                            pass
                        break
            proc.join()
        finally:
            if proc.is_alive():
                _stop(proc)
            results.close()
    finally:
        try:
            os.remove(audio_path)
        except OSError:
            pass

    if result is None:
        raise JobFailed(
            scrub(
                "diarization failed: the diarizer exited with code "
                f"{proc.exitcode} without an answer"
            )
        ) from None
    status, payload = result
    if status == "access":
        raise JobFailed(scrub(_access_message(str(payload)))) from None
    if status == "err":
        raise JobFailed(scrub(f"diarization failed: {payload}")) from None
    turns = [Turn(float(s), float(e), str(label)) for s, e, label in payload]
    return sorted((t for t in turns if t.end > t.start), key=lambda t: t.start)


# ---------------------------------------------------------------------------
# Speakers for words
# ---------------------------------------------------------------------------


def _label(mid: float, turns: list[Turn]) -> str | None:
    """The turn containing *mid*, else the nearest one (the earlier on a tie)."""
    best: str | None = None
    best_distance = float("inf")
    for turn in turns:
        if turn.start <= mid < turn.end:
            return turn.speaker
        distance = turn.start - mid if mid < turn.start else mid - turn.end
        if distance < best_distance:
            best, best_distance = turn.speaker, distance
    return best


def assign_speakers(seg: Segment, turns: list[Turn]) -> list[Segment]:
    """*seg* with each word's speaker, split where the speaker changes.

    *turns* are sorted by start and do not overlap. Without turns, or
    without words, *seg* comes back whole with no speaker.
    """
    if not turns or not seg.words:
        return [dataclasses.replace(seg, speaker=None)]
    labels = [_label((w.start + w.end) / 2, turns) for w in seg.words]
    # A lone word between two words of one other speaker takes theirs.
    smoothed = list(labels)
    for i in range(1, len(labels) - 1):
        if labels[i - 1] == labels[i + 1] != labels[i]:
            smoothed[i] = labels[i - 1]

    runs: list[tuple[str | None, list[Word]]] = []
    for word, label in zip(seg.words, smoothed, strict=True):
        if runs and runs[-1][0] == label:
            runs[-1][1].append(word)
        else:
            runs.append((label, [word]))
    if len(runs) == 1:
        return [dataclasses.replace(seg, speaker=runs[0][0])]
    last = len(runs) - 1
    return [
        dataclasses.replace(
            seg,
            start=seg.start if i == 0 else words[0].start,
            end=seg.end if i == last else words[-1].end,
            text=" ".join(w.word for w in words),
            words=words,
            speaker=label,
        )
        for i, (label, words) in enumerate(runs)
    ]
