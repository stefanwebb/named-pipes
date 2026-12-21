"""
© 2025–2026, Stefan Webb. Some Rights Reserved.

Except where otherwise noted, this work is licensed under a
Creative Commons Attribution-ShareAlike 4.0 International License
https://creativecommons.org/licenses/by-sa/4.0/deed.en

STT-batch backend for the offline recognizers mlx-audio loads: Qwen3-ASR,
Cohere Transcribe, IBM Granite Speech, Microsoft VibeVoice-ASR.

mlx-audio gives every recognizer one call, ``model.generate(audio)``, but
what each takes and returns differs: how the language is said, whether it
takes a vocabulary, whether it times the words. A :class:`Family` holds
those differences for one kind of model. A model of no known family is run
with the plain call and no assumptions.

Word times come from the model where it has them (Cohere Transcribe). A
family without them sends segments with no words, and the server times the
words with its forced aligner (``Capabilities.word_times``).

Streaming recognizers are refused: stt-batch runs offline models only.
"""

from __future__ import annotations

import logging
import platform
import re
import sys
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np

from named_pipes import models
from named_pipes.stt.pipeline.base import SAMPLE_RATE, VAD
from named_pipes.stt_batch import aligning
from named_pipes.stt_batch.backends import (
    Capabilities,
    JobContext,
    Segment,
    STTBatchBackend,
    TranscribeOptions,
    Word,
)
from named_pipes.stt_batch.pieces import plan_pieces

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class Heard:
    """One stretch of a piece: what was said, when, and the words if timed.

    Times are seconds from the start of the piece.
    """

    text: str
    start: float
    end: float
    #: ``(word, start, end)`` for every word; ``None`` when the model times none.
    words: list[tuple[str, float, float]] | None = None
    #: The language the model says this is, as a code; ``None`` if it says none.
    language: str | None = None


#: ``recognize(model, samples, language, vocabulary)``: one model call.
Recognize = Callable[[Any, np.ndarray, str | None, list[str] | None], list[Heard]]


@dataclass(frozen=True)
class Family:
    """How one kind of mlx-audio recognizer is called and what it can do."""

    name: str
    #: Part of the model class's module name (``qwen3_asr``), and parts of
    #: repository names, by which a model is recognised before it is loaded.
    module: str
    marks: tuple[str, ...]
    recognize: Recognize
    capabilities: Capabilities
    #: Language codes it accepts; empty for any.
    languages: tuple[str, ...] = ()
    #: The longest piece it is given at once, in seconds.
    max_piece_s: float = 120.0


def _number(value: Any) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _plain(out: Any, piece_s: float) -> list[Heard]:
    """What a ``generate`` result holds: its segments if they have times and
    text, else the whole text over the whole piece."""
    heard = []
    for seg in getattr(out, "segments", None) or []:
        if not isinstance(seg, dict):
            continue
        text = str(seg.get("text") or "").strip()
        start, end = _number(seg.get("start")), _number(seg.get("end"))
        if not text or start is None or end is None or end < start:
            continue
        heard.append(Heard(text, start, end, _words(seg.get("words"))))
    if heard:
        return heard
    text = str(getattr(out, "text", "") or "").strip()
    return [Heard(text, 0.0, piece_s)] if text else []


def _words(raw: Any) -> list[tuple[str, float, float]] | None:
    """A segment's ``words`` as ``(word, start, end)``; ``None`` unless every
    word has a time."""
    if not isinstance(raw, list) or not raw:
        return None
    words = []
    for item in raw:
        if not isinstance(item, dict):
            return None
        word = str(item.get("word") or item.get("text") or "").strip()
        start, end = _number(item.get("start")), _number(item.get("end"))
        if not word or start is None or end is None:
            return None
        words.append((word, start, max(end, start)))
    return words


# --- Qwen3-ASR ------------------------------------------------------------

#: The names Qwen3-ASR gives the languages it detects, as codes.
_QWEN_NAMES = {
    "arabic": "ar", "cantonese": "yue", "chinese": "zh", "czech": "cs",
    "danish": "da", "dutch": "nl", "english": "en", "filipino": "fil",
    "finnish": "fi", "french": "fr", "german": "de", "greek": "el",
    "hindi": "hi", "hungarian": "hu", "indonesian": "id", "italian": "it",
    "japanese": "ja", "korean": "ko", "macedonian": "mk", "malay": "ms",
    "persian": "fa", "polish": "pl", "portuguese": "pt", "romanian": "ro",
    "russian": "ru", "spanish": "es", "swedish": "sv", "thai": "th",
    "turkish": "tr", "vietnamese": "vi",
}  # fmt: skip


def _qwen3(model, samples, language, vocabulary) -> list[Heard]:
    # It takes a code or a name for the language, and detects it when given none.
    out = model.generate(samples, language=language, hotwords=vocabulary or None)
    said = out.language[0] if isinstance(out.language, list) else out.language
    code = _QWEN_NAMES.get(str(said).lower()) if said else None
    text = str(out.text or "").strip()
    piece_s = len(samples) / SAMPLE_RATE
    return [Heard(text, 0.0, piece_s, language=code)] if text else []


# --- Cohere Transcribe ----------------------------------------------------

_COHERE_LANGUAGES = (
    "ar", "de", "el", "en", "es", "fr", "it", "ja", "ko", "nl", "pl", "pt", "vi", "zh",
)  # fmt: skip


def _cohere(model, samples, language, vocabulary) -> list[Heard]:
    # It does not detect the language: English unless told. Its alignment
    # head times every word.
    out = model.generate(
        samples,
        language=language or "en",
        word_timestamps=True,
        sample_rate=SAMPLE_RATE,
    )
    return _plain(out, len(samples) / SAMPLE_RATE)


# --- IBM Granite Speech ---------------------------------------------------

_GRANITE_LANGUAGES = ("en", "fr", "de", "es", "pt", "ja")


def _granite(model, samples, language, vocabulary) -> list[Heard]:
    # `source_language` says what is spoken; `language` would translate.
    # Only the Plus checkpoints time words, and only they accept the flag.
    out = model.generate(
        samples,
        source_language=language,
        hotwords=vocabulary or None,
        punctuate=True,
        word_timestamps=bool(getattr(model, "is_plus", False)),
    )
    return _plain(out, len(samples) / SAMPLE_RATE)


# --- Microsoft VibeVoice-ASR ----------------------------------------------


#: A segment that is one bracketed marker and nothing else: VibeVoice-ASR
#: reports what is not speech this way (``[Silence]``, ``[Music]``).
_MARKER = re.compile(r"\[[^\[\]]*\]")


def _vibevoice(model, samples, language, vocabulary) -> list[Heard]:
    # It answers with segments (start, end, speaker, content) and takes no
    # language. Its speaker numbers start afresh in each piece, so they are
    # not used: the server's diarizer labels the speakers of the whole file.
    out = model.generate(
        samples, sampling_rate=SAMPLE_RATE, hotwords=vocabulary or None
    )
    heard = _plain(out, len(samples) / SAMPLE_RATE)
    # What is not speech is not part of the transcript.
    return [h for h in heard if not _MARKER.fullmatch(h.text)]


def _generic(model, samples, language, vocabulary) -> list[Heard]:
    return _plain(model.generate(samples), len(samples) / SAMPLE_RATE)


_TEXT_ONLY = Capabilities(word_times=False)

FAMILIES: tuple[Family, ...] = (
    Family(
        "qwen3-asr",
        "qwen3_asr",
        ("qwen3-asr",),
        _qwen3,
        replace(_TEXT_ONLY, vocabulary=True, language_detection=True),
    ),
    Family(
        "cohere-transcribe",
        "cohere_asr",
        ("cohere-transcribe",),
        _cohere,
        Capabilities(word_times=True),
        languages=_COHERE_LANGUAGES,
    ),
    Family(
        "granite-speech",
        "granite_speech",
        ("granite-speech",),
        _granite,
        replace(_TEXT_ONLY, vocabulary=True),
        languages=_GRANITE_LANGUAGES,
        max_piece_s=60.0,
    ),
    Family(
        "vibevoice-asr",
        "vibevoice_asr",
        ("vibevoice-asr",),
        _vibevoice,
        replace(_TEXT_ONLY, vocabulary=True),
    ),
)
#: A model of no known family: the plain call, and the aligner for the words
#: unless its segments carry them.
GENERIC = Family("generic", "", (), _generic, _TEXT_ONLY, max_piece_s=30.0)


def family_of_name(model: str | None) -> Family:
    """The family a repository's name suggests, before the model is loaded."""
    name = (model or "").lower()
    for family in FAMILIES:
        if any(mark in name for mark in family.marks):
            return family
    return GENERIC


def family_of_model(model: Any) -> Family | None:
    """The family of a loaded mlx-audio model, by its class's module."""
    module = type(model).__module__
    for family in FAMILIES:
        if family.module in module.split("."):
            return family
    # e.g. ``cohere_asr_v2``: a later version of a known family.
    for family in FAMILIES:
        if any(part.startswith(family.module) for part in module.split(".")):
            return family
    return None


class MLXAudioBackend(STTBatchBackend):
    """An offline recognizer loaded by mlx-audio, on Apple silicon.

    The file is cut at silences into pieces the model takes at once. A piece
    with speech gets one model call; a piece without is skipped.

    Options (``STTBatchConfig.backend_kwargs``):

    - ``max_piece_s``: the longest piece sent to the model, in seconds
      (default: the model family's, 120 for most).
    - ``vad``: the VAD that finds silences, any name in
      ``named_pipes.stt.pipeline.registry`` (default ``"silero"``).
    - ``build``: the folder of the repository to load, for a repository
      that holds several builds (``"4bit"``). A registry entry names its own.
    """

    name = "mlx_audio"
    capabilities = _TEXT_ONLY
    license = "the model's own (see `cpipe --models stt-batch`); mlx-audio MIT"
    runtime = "mlx"
    description = (
        "Offline recognizers that mlx-audio loads (Qwen3-ASR, Cohere "
        "Transcribe, Granite Speech, VibeVoice-ASR): the file cut at silences."
    )
    default_model = "mlx-community/cohere-transcribe-2.0-6bit"

    def __init__(self, model: str | None, options: dict):
        super().__init__(model, options)
        self.family = family_of_name(self.model)
        # What the name suggests, so that a request made while the model
        # loads is checked against the right things; load() confirms it.
        self.capabilities = self.family.capabilities
        self.languages = self.family.languages
        piece = options.get("max_piece_s")
        self.max_piece_s = float(self.family.max_piece_s if piece is None else piece)
        if not self.max_piece_s > 0:
            raise ValueError(f"max_piece_s must be above 0, not {self.max_piece_s}")
        self.build: str | None = options.get("build")
        self._vad_name = str(options.get("vad", "silero"))
        self._vad: VAD | None = None
        self._m: Any = None
        self._mx: Any = None

    def load(self) -> None:
        if sys.platform != "darwin" or platform.machine() != "arm64":
            raise RuntimeError(
                "the mlx_audio backend needs macOS on Apple silicon (mlx-audio "
                f"runs on MLX); this is {sys.platform} on {platform.machine()}"
            )
        import mlx.core as mx
        from mlx_audio.stt import load as load_stt

        from named_pipes.stt.pipeline import registry

        assert self.model is not None
        if self.build:
            model = load_stt(self._build_folder())
        else:
            # A model the registry lists is always the revision it pins.
            model = load_stt(self.model, **models.pin(self.model))
        if hasattr(model, "create_streaming_session"):
            raise RuntimeError(
                f"{self.model} is a streaming recognizer: stt-batch runs "
                "offline models only. Use the stt server for it."
            )
        family = family_of_model(model)
        if family is not None and family is not self.family:
            self.family = family
            self.capabilities = family.capabilities
            self.languages = family.languages
            if self.options.get("max_piece_s") is None:
                self.max_piece_s = family.max_piece_s
        if self.family.name == "granite-speech" and getattr(model, "is_plus", False):
            # A Plus checkpoint times its words.
            self.capabilities = replace(self.capabilities, word_times=True)
        vad = registry.build("vad", self._vad_name)
        vad.load()
        self._mx, self._m, self._vad = mx, model, vad

    def _build_folder(self) -> str:
        """The folder of the build to load, fetched at the pinned revision."""
        from huggingface_hub import snapshot_download

        assert self.model is not None and self.build is not None
        # Only this build's files, at the revision the registry pins.
        root = snapshot_download(
            self.model,
            allow_patterns=[f"{self.build}/*"],
            revision=models.revision_of(self.model),
        )
        folder = Path(str(root)) / self.build
        if not (folder / "config.json").is_file():
            raise FileNotFoundError(
                f"{self.model} has no build {self.build!r}: no {self.build}/config.json"
            )
        return str(folder)

    def transcribe(
        self,
        audio: np.ndarray,
        duration_s: float,
        options: TranscribeOptions,
        ctx: JobContext,
    ) -> None:
        if audio.size == 0:
            ctx.progress(duration_s, duration_s)
            return
        assert self._vad is not None and self._m is not None, "load() first"
        last_start = 0.0
        told_language = False
        for piece in plan_pieces(audio, self._vad, self.max_piece_s):
            if ctx.cancel_event.is_set():
                return
            start_s, end_s = piece.start / SAMPLE_RATE, piece.end / SAMPLE_RATE
            if piece.speech:
                samples = audio[piece.start : piece.end]
                try:
                    heard = self._recognize(samples, options)
                except Exception as exc:
                    if ctx.cancel_event.is_set():
                        return
                    log.warning("%s: a piece failed: %s", self.model, exc)
                    ctx.failed(start_s, end_s, str(exc) or type(exc).__name__)
                else:
                    if ctx.cancel_event.is_set():
                        return
                    for item in heard:
                        if item.language and not told_language:
                            ctx.language(item.language)
                            told_language = True
                        for seg in _segments(
                            item, start_s, min(end_s, duration_s), last_start
                        ):
                            last_start = seg.start
                            ctx.segment(
                                replace(seg, language=options.language or item.language)
                            )
            ctx.progress(end_s, duration_s)

    def _recognize(
        self, samples: np.ndarray, options: TranscribeOptions
    ) -> list[Heard]:
        """One model call over *samples*; what it heard, in piece time."""
        assert self._mx is not None
        vocabulary = options.vocabulary if self.capabilities.vocabulary else None
        try:
            return self.family.recognize(self._m, samples, options.language, vocabulary)
        finally:
            self._mx.clear_cache()


def _segments(
    heard: Heard, piece_start: float, piece_end: float, not_before: float
) -> list[Segment]:
    """*heard* as segments in file time, kept inside the piece and in order.

    A stretch the model timed word by word is cut into sentences, as a
    transcript wants them; one with no word times is a single segment with
    no words, for the server's aligner to time and cut. Nothing for a
    stretch with no text.
    """
    text = heard.text.strip()
    if not text:
        return []
    floor = max(piece_start, not_before)

    def at(t: float) -> float:
        return min(max(t + piece_start, floor), max(piece_end, floor))

    if not heard.words:
        start = at(heard.start)
        return [Segment(start, max(at(heard.end), start), text, [])]
    words = []
    for word, w_start, w_end in heard.words:
        w_start = at(w_start)
        words.append({"word": word, "start": w_start, "end": max(at(w_end), w_start)})
    return [
        Segment(
            sentence[0]["start"],
            max(sentence[-1]["end"], sentence[0]["start"]),
            " ".join(w["word"] for w in sentence),
            [Word(w["word"], w["start"], w["end"]) for w in sentence],
        )
        for sentence in aligning.sentences(words)
    ]
