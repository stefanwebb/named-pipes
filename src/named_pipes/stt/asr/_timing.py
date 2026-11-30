"""© 2025–2026, Stefan Webb. Some Rights Reserved.

Except where otherwise noted, this work is licensed under a
Creative Commons Attribution-ShareAlike 4.0 International License
https://creativecommons.org/licenses/by-sa/4.0/deed.en

Shared helpers for recognizer token timings (``ASRUpdate.timings``).

Recognizers rarely emit their raw tokens verbatim: adapters strip language
tags, collapse whitespace, strip the hypothesis, join segments. The
:class:`CharTimeline` maps the text an adapter actually emits back to the
timed source tokens it came from, character by character, so the emitted
``TokenTiming`` texts always concatenate to the emitted text exactly (the
contract in :mod:`named_pipes.stt.pipeline.base`).

Every backend applies a signed ``timing_offset_ms`` to its raw times (see
:func:`shift`); the per-backend calibration is documented in each module.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Iterable

from named_pipes.stt.pipeline.base import TokenTiming


def shift(t: float, offset_s: float, hi: float | None = None) -> float:
    """Apply a calibration offset, clamped to ``[0, hi]`` seconds."""
    t = max(0.0, t + offset_s)
    if hi is not None:
        t = min(t, max(0.0, hi))
    return round(t, 4)


class CharTimeline:
    """Maps emitted text back to the timed source tokens that produced it.

    :meth:`push` source tokens in order; every non-whitespace character is
    queued with its token's span. :meth:`take` consumes one queued character
    per non-whitespace character of the emitted text and returns
    ``TokenTiming`` pieces that concatenate to that text exactly: a new piece
    starts at whitespace or where the source token changes, and whitespace
    attaches to the following character (word-initial tokens carry their
    leading space). :meth:`drop` discards characters the adapter removed
    (e.g. a language tag). If the queue runs dry (the adapter invented
    characters), the last known time is reused.
    """

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self._q: deque[tuple[int, float, float]] = deque()
        self._n = 0
        self._last: tuple[int, float, float] = (-1, 0.0, 0.0)

    def __len__(self) -> int:
        return len(self._q)

    def push(self, text: str, start: float, end: float) -> None:
        self._n += 1
        for ch in text:
            if not ch.isspace():
                self._q.append((self._n, start, end))

    def drop(self, n: int) -> None:
        for _ in range(min(n, len(self._q))):
            self._last = self._q.popleft()

    def take(self, text: str) -> list[TokenTiming]:
        pieces: list[list] = []  # [text, source id, start, end]
        ws = ""
        for ch in text:
            if ch.isspace():
                ws += ch
                continue
            if self._q:
                self._last = self._q.popleft()
            src, start, end = self._last
            if ws or not pieces or pieces[-1][1] != src:
                pieces.append([ws + ch, src, start, end])
                ws = ""
            else:
                pieces[-1][0] += ch
        if ws:
            if pieces:
                pieces[-1][0] += ws
            else:
                t = self._last[2]
                pieces.append([ws, -1, t, t])
        return [TokenTiming(p[0], p[2], p[3]) for p in pieces]


def align_text(
    text: str, tokens: Iterable[tuple[str, float, float]]
) -> list[TokenTiming]:
    """Split ``text`` into timed pieces following ``(token, start, end)`` source
    tokens whose non-whitespace characters spell it (in order)."""
    tl = CharTimeline()
    for tok, start, end in tokens:
        tl.push(tok, start, end)
    return tl.take(text)


def slice_from(timings: list[TokenTiming], pos: int) -> list[TokenTiming]:
    """Timings covering ``text[pos:]`` of the text the timings spell (a piece
    straddling ``pos`` is cut, keeping its times)."""
    out: list[TokenTiming] = []
    at = 0
    for t in timings:
        n = len(t.text)
        if at + n > pos:
            cut = max(0, pos - at)
            out.append(TokenTiming(t.text[cut:], t.start, t.end) if cut else t)
        at += n
    return out
