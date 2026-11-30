"""Shared checks for recognizer token timings (``ASRUpdate.timings``)."""

from __future__ import annotations

from itertools import pairwise

from named_pipes.stt.pipeline import tokens_to_words


def replay(updates) -> tuple[str, list]:
    """Apply updates as the engine does: deltas extend, revisions replace."""
    text, timings = "", []
    for u in updates:
        if u.text is not None:
            text = u.text
            if u.timings is not None:
                timings = list(u.timings)
        elif u.delta:
            text += u.delta
            if u.timings is not None:
                timings.extend(u.timings)
    return text, timings


def check_timings(updates, audio_s: float) -> tuple[str, list]:
    """Timings spell the transcript, are monotonic and lie inside the audio."""
    text, timings = replay(updates)
    assert timings, "no timings emitted"
    assert "".join(t.text for t in timings) == text
    starts = [t.start for t in timings]
    assert all(b >= a - 1e-6 for a, b in pairwise(starts)), starts
    for t in timings:
        assert 0.0 <= t.start <= t.end <= audio_s + 1e-6, (t, audio_s)
    assert [w.word for w in tokens_to_words(timings)] == text.split()
    return text, timings
