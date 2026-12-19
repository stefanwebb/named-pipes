"""
© 2025–2026, Stefan Webb. Some Rights Reserved.

Except where otherwise noted, this work is licensed under a
Creative Commons Attribution-ShareAlike 4.0 International License
https://creativecommons.org/licenses/by-sa/4.0/deed.en

What the ``align`` job needs beside the server: the configured aligner's
limits, where a long file is cut, and how aligned words become segments.

Nothing here imports a model runtime: :func:`aligner_info` imports the
aligner's module only to read its ``max_audio_s`` class attribute.
"""

import importlib
import importlib.util
import itertools
import re
from bisect import bisect_right
from dataclasses import dataclass
from typing import Protocol

import numpy as np

from named_pipes.stt.pipeline import registry
from named_pipes.stt.pipeline.base import WordTiming
from named_pipes.stt_batch.formats import _ends_sentence

__all__ = [
    "LANGUAGE_CODE",
    "AlignerHandle",
    "AlignerInfo",
    "aligner_info",
    "hypotheses",
    "missing_packages",
    "place_words",
    "plan_cuts",
    "sentences",
]

#: The shape of a language code: ``en``, ``pt-BR``, ``zh-Hant-TW``.
LANGUAGE_CODE = re.compile(r"^[A-Za-z]{2,3}(-[A-Za-z0-9]{2,8})*$")


@dataclass(frozen=True)
class AlignerInfo:
    """What the server needs to know of an aligner before running it."""

    name: str
    #: The registry's default model.
    model: str | None
    #: Longest audio one call accepts, in seconds; ``None``: no limit.
    max_audio_s: float | None
    #: The language codes it supports; ``None``: any.
    languages: tuple[str, ...] | None
    #: The pip packages it needs beyond the ``stt`` extra.
    requires: tuple[str, ...]


def aligner_info(name: str) -> AlignerInfo:
    """The registry aligner *name*, with its class's ``max_audio_s``."""
    spec = registry.spec("aligner", name)
    module_name, cls_name = spec.target.split(":")
    cls = getattr(importlib.import_module(module_name), cls_name)
    max_audio_s = getattr(cls, "max_audio_s", None)
    return AlignerInfo(
        name=name,
        model=spec.default_model,
        max_audio_s=None if max_audio_s is None else float(max_audio_s),
        languages=_language_codes(spec.languages),
        requires=tuple(spec.requires),
    )


def _language_codes(languages: str) -> tuple[str, ...] | None:
    """The registry's free-text *languages* as codes; None unless all are codes."""
    items = [item.strip() for item in languages.split(",")]
    if all(LANGUAGE_CODE.match(item) for item in items):
        return tuple(items)
    return None


def missing_packages(info: AlignerInfo) -> list[str]:
    """The pip packages of *info* that cannot be imported."""
    return [
        pkg
        for pkg in info.requires
        if importlib.util.find_spec(pkg.replace("-", "_")) is None
    ]


class AlignerHandle(Protocol):
    """An aligner the job can call: ``SubprocessAligner`` or a test's fake."""

    def align(self, audio: np.ndarray, text: str) -> list[WordTiming]: ...

    def stop(self) -> None: ...


def plan_cuts(
    duration_s: float, limit_s: float, segments: list[tuple[float, float]]
) -> list[tuple[float, float]]:
    """Cut ``[0, duration_s]`` into pieces no longer than *limit_s*.

    The cuts go in the gaps between the backend's *segments* (``(start,
    end)``), at each gap's midpoint: the widest gap in the second half of
    the window if there is one, else the widest anywhere in it, else a hard
    cut at the window's end.
    """
    ordered = sorted(segments)
    gaps = [
        ((prev[1] + nxt[0]) / 2, max(0.0, nxt[0] - prev[1]))
        for prev, nxt in itertools.pairwise(ordered)
    ]
    pieces: list[tuple[float, float]] = []
    cur = 0.0
    while duration_s - cur > limit_s:
        end = cur + limit_s
        late = [g for g in gaps if cur + limit_s / 2 <= g[0] < end]
        inside = late or [g for g in gaps if cur < g[0] < end]
        cut = max(inside, key=lambda g: g[1])[0] if inside else end
        pieces.append((cur, cut))
        cur = cut
    pieces.append((cur, duration_s))
    return pieces


def hypotheses(
    pieces: list[tuple[float, float]], words: list[tuple[str, float, float]]
) -> list[str]:
    """The backend's *words* (``(word, start, end)``) of each piece, by midpoint."""
    starts = [start for start, _ in pieces]
    out: list[list[str]] = [[] for _ in pieces]
    for word, start, end in words:
        k = bisect_right(starts, (start + end) / 2) - 1
        out[min(max(k, 0), len(pieces) - 1)].append(word)
    return [" ".join(ws) for ws in out]


def place_words(
    tokens: list[str],
    timings: list[WordTiming],
    piece_start: float,
    piece_end: float,
) -> list[dict]:
    """The piece's *tokens* with the aligner's *timings*, in file time.

    Only the times are taken from *timings*: each word is the token as
    given. Times are clamped into the piece and never go backwards. Raises
    ``ValueError`` when the counts differ.
    """
    if len(timings) != len(tokens):
        raise ValueError(f"the aligner returned {len(timings)} words for {len(tokens)}")

    def clamp(t: float) -> float:
        return min(max(float(t) + piece_start, piece_start), piece_end)

    words = []
    last = piece_start
    for token, timing in zip(tokens, timings, strict=True):
        start = max(clamp(timing.start), last)
        end = max(clamp(timing.end), start)
        words.append({"word": token, "start": start, "end": end, "confidence": None})
        last = start
    return words


def sentences(words: list[dict]) -> list[list[dict]]:
    """*words* in sentences: each ends after ``.``, ``?``, ``!`` or ``…``."""
    out: list[list[dict]] = []
    current: list[dict] = []
    for w in words:
        current.append(w)
        if _ends_sentence(w["word"]):
            out.append(current)
            current = []
    if current:
        out.append(current)
    return out
