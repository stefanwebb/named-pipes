"""Shared helpers for the tests/test_stt_enhance_*.py suites (not collected)."""

from __future__ import annotations

import hashlib
import os
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

SR = 16000


def say(text: str, voice: str, out_dir: Path) -> np.ndarray:
    """Synthesise 16 kHz mono speech with macOS ``say`` (skips elsewhere)."""
    if shutil.which("say") is None:
        pytest.skip("macOS `say` not available")
    sf = pytest.importorskip("soundfile")
    path = Path(out_dir) / f"{voice}-{hashlib.md5(text.encode()).hexdigest()[:10]}.wav"
    if not path.exists():
        try:
            subprocess.run(
                [
                    "say",
                    "-v",
                    voice,
                    "-o",
                    str(path),
                    "--file-format=WAVE",
                    "--data-format=LEI16@16000",
                    text,
                ],
                check=True,
                capture_output=True,
                timeout=60,
            )
        except (subprocess.SubprocessError, OSError) as e:
            pytest.skip(f"`say -v {voice}` failed: {e}")
    audio, sr = sf.read(str(path), dtype="float32")
    assert sr == SR
    return audio


TARGET_TEXT = (
    "Good morning. I would like to book a table for four people this Friday evening, "
    "around seven thirty if possible. We would prefer somewhere quiet near the window."
)
COMPETITOR_TEXT = (
    "The quarterly figures came in lower than expected, mostly because shipping costs went "
    "up again in the autumn. We should revisit the supplier contracts before the board meeting."
)
ENROLL_TEXT = (
    "Hello, this is my voice sample. I am speaking clearly so the system can learn "
    "how I sound before the call begins."
)


def stream(enh, x: np.ndarray, sizes=None, seed: int = 0) -> np.ndarray:
    """Feed ``x`` in chunks (random sizes by default); check same-length output."""
    rng = np.random.default_rng(seed)
    out, i = [], 0
    while i < len(x):
        n = int(sizes) if sizes is not None else int(rng.integers(1, 2000))
        c = x[i : i + n]
        y = enh.process(c)
        assert isinstance(y, np.ndarray) and y.dtype == np.float32
        assert len(y) == len(c), f"process returned {len(y)} samples for {len(c)}"
        out.append(y)
        i += n
    return np.concatenate(out)


def si_sdr(est: np.ndarray, ref: np.ndarray) -> float:
    a = float(np.dot(est, ref) / (np.dot(ref, ref) + 1e-12))
    t = a * ref
    e = est - t
    return float(10 * np.log10(np.dot(t, t) / (np.dot(e, e) + 1e-12)))


def aligned_si_sdr(enh, y: np.ndarray, ref: np.ndarray) -> float:
    d = round(enh.delay_ms * SR / 1000)
    return si_sdr(y[d:], ref[: len(y) - d])


def xcorr_lag(y: np.ndarray, x: np.ndarray, max_lag: int = 4000) -> int:
    m = min(len(x), len(y))
    n = 1 << int(np.ceil(np.log2(2 * m)))
    c = np.fft.irfft(np.fft.rfft(y[:m], n) * np.conj(np.fft.rfft(x[:m], n)), n)
    lags = np.concatenate([np.arange(0, max_lag), np.arange(-max_lag, 0)])
    vals = np.concatenate([c[:max_lag], c[-max_lag:]])
    return int(lags[int(np.argmax(vals))])


def white(n: int, seed: int = 1) -> np.ndarray:
    return np.random.default_rng(seed).standard_normal(n).astype(np.float32)


def cached(path: Path, hint: str) -> Path:
    """Skip unless ``path`` exists (set NAMED_PIPES_TEST_DOWNLOAD=1 to fetch)."""
    if not Path(path).exists() and os.environ.get("NAMED_PIPES_TEST_DOWNLOAD") != "1":
        pytest.skip(
            f"{path} not downloaded ({hint}, or set NAMED_PIPES_TEST_DOWNLOAD=1)"
        )
    return Path(path)
