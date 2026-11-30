"""Tests for ``asr:moonshine-v2`` (Moonshine v2 streaming via moonshine-voice).

The real-model tests skip unless moonshine-voice is installed, the model is
already in Moonshine's download cache, and macOS ``say`` is available.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import tempfile

import numpy as np
import pytest

from named_pipes.stt.asr.moonshine import MoonshineV2ASR

SENTENCE = (
    "The quick brown fox jumps over the lazy dog. Please book a table for two at seven."
)


def test_options_are_cheap():
    asr = MoonshineV2ASR()
    assert asr.model == "medium"
    assert asr.latency_ms == 300
    assert not asr.emits_eou
    assert MoonshineV2ASR("tiny", update_interval=0.5).latency_ms == 500


def test_registry_entry_builds():
    from named_pipes.stt.pipeline import build

    asr = build("asr", "moonshine-v2")
    assert isinstance(asr, MoonshineV2ASR)
    assert asr.model == "medium"


def test_bad_model_rejected_on_load():
    pytest.importorskip("moonshine_voice")
    with pytest.raises(ValueError):
        MoonshineV2ASR("enormous").load()


def _cached_size() -> str | None:
    try:
        from moonshine_voice.download_file import get_cache_dir
    except ImportError:
        return None
    root = os.path.join(str(get_cache_dir()), "download.moonshine.ai", "model")
    for size in ("tiny", "small", "medium"):
        d = os.path.join(root, f"{size}-streaming-en")
        if os.path.isdir(d) and any(os.scandir(d)):
            return size
    return None


@pytest.fixture(scope="module")
def size():
    pytest.importorskip("moonshine_voice")
    s = _cached_size()
    if s is None:
        pytest.skip("no Moonshine v2 streaming model in the moonshine_voice cache")
    return s


@pytest.fixture(scope="module")
def wav_path():
    if shutil.which("say") is None:
        pytest.skip("macOS `say` not available")
    d = tempfile.mkdtemp()
    path = os.path.join(d, "fox.wav")
    subprocess.run(
        [
            "say",
            "-o",
            path,
            "--file-format=WAVE",
            "--data-format=LEI16@16000",
            SENTENCE,
        ],
        check=True,
    )
    return path


@pytest.fixture(scope="module")
def asr(size):
    """One loaded model for the component tests in this module."""
    a = MoonshineV2ASR(size)
    a.load()
    yield a
    a.close()


def _words(text: str) -> set[str]:
    return {w.strip(".,!?").lower() for w in text.split()}


def test_streaming_transcript(asr, wav_path):
    from named_pipes.stt.pipeline.audio_io import load_audio

    audio = load_audio(wav_path)
    for _ in range(2):  # second pass checks reset()
        asr.reset()
        text, partials = "", 0
        for i in range(0, len(audio), 1280):
            for u in asr.accept(audio[i : i + 1280]):
                assert u.text is not None and not u.delta
                text, partials = u.text, partials + 1
        for u in asr.flush():
            text = u.text
        assert partials >= 2, "expected incremental hypotheses before flush"
        assert {"quick", "brown", "fox", "lazy", "table"} <= _words(text), text
    asr.reset()
    assert asr.flush() == []  # nothing fed since reset


def test_silence_yields_nothing(asr):
    asr.reset()
    out = asr.accept(np.zeros(16000, dtype=np.float32)) + asr.flush()
    assert all(not (u.text or "").strip() for u in out)


def test_pipeline_run_file(asr, wav_path, monkeypatch):
    from named_pipes.stt.pipeline import PipelineConfig, VoicePipeline

    # Reuse the module's loaded model instead of loading a second copy.
    monkeypatch.setattr(asr, "load", lambda: None)
    monkeypatch.setattr(asr, "close", lambda: None)
    p = VoicePipeline(
        PipelineConfig(asr="moonshine-v2", vad="energy", turn="silence"),
        components={"asr": asr},
    )
    try:
        stats = p.run_file(wav_path, trailing_silence_ms=1200)
    finally:
        p.close()
    assert len(stats["turns"]) == 1
    turn = stats["turns"][0]
    assert {"quick", "fox", "table"} <= _words(turn["text"]), turn["text"]
    assert "thank" not in _words(turn["text"])
    assert turn["first_token_ms"] is not None
    assert stats["rtf"] < 1.0
