"""
© 2025–2026, Stefan Webb. Some Rights Reserved.

Except where otherwise noted, this work is licensed under a
Creative Commons Attribution-ShareAlike 4.0 International License
https://creativecommons.org/licenses/by-sa/4.0/deed.en

Text chunker: turns a stream of LLM tokens into chunks to synthesise.

Two-stage policy, to cut time to first audio without hurting prosody:

1. The first chunk of an utterance is released early, at the first clause
   boundary (``, ; : —``) once it has at least ``first_min_words`` words, so
   speech starts before the LLM finishes its first sentence.
2. Later chunks are whole sentences. Very long runs without a boundary are
   split at the last clause boundary or space before ``max_chars``.

Common abbreviations ("Dr.", "e.g.") and decimals ("3.14") do not end a
sentence.
"""

from __future__ import annotations

import re

_SENTENCE_END = re.compile(r"(?<=[.!?…])[\"')\]]*\s+|\n+")
_CLAUSE_END = re.compile(r"(?<=[,;:])\s+|\s+[—–-]{1,2}\s+")
_ABBREVIATIONS = {
    "mr.",
    "mrs.",
    "ms.",
    "dr.",
    "prof.",
    "sr.",
    "jr.",
    "st.",
    "vs.",
    "etc.",
    "e.g.",
    "i.e.",
    "approx.",
    "no.",
    "fig.",
    "inc.",
    "ltd.",
    "co.",
    "u.s.",
    "a.m.",
    "p.m.",
}


class TextChunker:
    def __init__(self, first_min_words: int = 6, max_chars: int = 250):
        self.first_min_words = first_min_words
        self.max_chars = max_chars
        self._buf = ""
        self._first = True

    @property
    def pending(self) -> str:
        return self._buf

    @property
    def at_start(self) -> bool:
        """True until the first chunk of the utterance has been released."""
        return self._first

    def reset(self) -> None:
        self._buf = ""
        self._first = True

    def feed(self, text: str) -> list[str]:
        """Add *text*; return any chunks now ready to synthesise."""
        if not text:
            return []
        self._buf += text
        out: list[str] = []
        while True:
            chunk = self._take_one()
            if chunk is None:
                break
            if chunk.strip():
                out.append(chunk.strip())
                self._first = False
        return out

    def take_pending(self) -> str:
        """Release the buffer as a chunk without ending the utterance (used
        when the LLM pauses before the first clause boundary)."""
        rest = self._buf.strip()
        self._buf = ""
        if rest:
            self._first = False
        return rest

    def flush(self) -> list[str]:
        """Return whatever is buffered and start a new utterance."""
        rest = self._buf.strip()
        self.reset()
        return [rest] if rest else []

    # ------------------------------------------------------------------

    def _take_one(self) -> str | None:
        cut = self._sentence_cut()
        if self._first and self.first_min_words > 0:
            clause = self._clause_cut()
            if clause is not None and (cut is None or clause < cut):
                cut = clause
        if cut is None and len(self._buf) > self.max_chars:
            cut = self._forced_cut()
        if cut is None:
            return None
        chunk, self._buf = self._buf[:cut], self._buf[cut:]
        return chunk

    def _sentence_cut(self) -> int | None:
        for m in _SENTENCE_END.finditer(self._buf):
            head = self._buf[: m.start()]
            if m.group(0).startswith("\n") or not _ends_with_abbreviation(head):
                return m.end()
        return None

    def _clause_cut(self) -> int | None:
        for m in _CLAUSE_END.finditer(self._buf):
            if len(self._buf[: m.start()].split()) >= self.first_min_words:
                return m.end()
        return None

    def _forced_cut(self) -> int:
        window = self._buf[: self.max_chars]
        best = None
        for m in _CLAUSE_END.finditer(window):
            best = m.end()
        if best is None:
            space = window.rfind(" ")
            best = space + 1 if space > 0 else self.max_chars
        return best


def _ends_with_abbreviation(text: str) -> bool:
    words = text.split()
    if not words:
        return False
    last = words[-1].lower().lstrip("(\"'")
    return last in _ABBREVIATIONS or bool(re.fullmatch(r"(?:[a-z]\.){1,3}", last))
