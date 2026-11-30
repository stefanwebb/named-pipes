"""Shared fixtures for forced-aligner tests.

``word_clip`` builds a clip with sample-exact word labels: each word is
synthesised on its own with macOS ``say``, trimmed at -40 dB below its peak,
and the words are joined by known silences.
"""

from __future__ import annotations

import itertools
import shutil
import subprocess
import tempfile
import wave

import numpy as np
import pytest

SR = 16000


def cached(repo: str, filename: str) -> bool:
    """True if ``filename`` of ``repo`` is in the Hugging Face cache."""
    try:
        from huggingface_hub import try_to_load_from_cache
    except ImportError:
        return False
    return isinstance(try_to_load_from_cache(repo, filename), str)


def _say(word: str) -> np.ndarray:
    with tempfile.TemporaryDirectory() as d:
        path = f"{d}/w.wav"
        subprocess.run(
            [
                "say",
                "-o",
                path,
                "--file-format=WAVE",
                "--data-format=LEI16@16000",
                word,
            ],
            check=True,
        )
        with wave.open(path) as w:
            pcm = np.frombuffer(w.readframes(w.getnframes()), np.int16)
    return pcm.astype(np.float32) / 32768.0


def _trim(a: np.ndarray, frame: int = 80, rel_db: float = -40.0) -> np.ndarray:
    n = len(a) // frame
    rms = np.sqrt(np.mean(a[: n * frame].reshape(n, frame) ** 2, axis=1) + 1e-12)
    on = np.flatnonzero(rms >= rms.max() * 10 ** (rel_db / 20))
    return a[on[0] * frame : (on[-1] + 1) * frame]


def word_clip(
    words: list[str], gaps: list[float] | None = None, lead: float = 0.5
) -> tuple[np.ndarray, list[tuple[str, float, float]]]:
    """Audio and ``(word, start, end)`` labels; skips without ``say``."""
    if shutil.which("say") is None:
        pytest.skip("macOS `say` not available")
    gaps = gaps or [0.15] * (len(words) - 1)
    parts = [np.zeros(int(lead * SR), np.float32)]
    t, labels = lead, []
    for i, word in enumerate(words):
        if i:
            n = int(round(gaps[i - 1] * SR))
            parts.append(np.zeros(n, np.float32))
            t += n / SR
        w = _trim(_say(word))
        parts.append(w)
        labels.append((word, t, t + len(w) / SR))
        t += len(w) / SR
    parts.append(np.zeros(int(0.8 * SR), np.float32))
    audio = np.concatenate(parts)
    return (audio / np.abs(audio).max() * 0.5).astype(np.float32), labels


def check_contract(words, text: str, duration: float) -> None:
    """One timing per input word, spelled as given, ordered, inside the audio."""
    assert [w.word for w in words] == text.split()
    for a, b in itertools.pairwise(words):
        assert b.start >= a.start - 1e-6
        assert b.start >= a.end - 1e-6
    for w in words:
        assert 0.0 <= w.start <= w.end <= duration + 1e-6, w


def start_errors(words, labels) -> np.ndarray:
    return np.array([w.start - lab[1] for w, lab in zip(words, labels, strict=True)])
