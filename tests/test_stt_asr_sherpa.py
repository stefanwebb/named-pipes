"""Tests for the sherpa-onnx streaming transducers (``asr:parakeet-unified``
and the generic ``SherpaOnlineASR``).

The real-model tests skip unless sherpa-onnx is installed, the ONNX export is
already in the Hugging Face cache (they never download), and macOS ``say`` is
available.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import tempfile

import numpy as np
import pytest

from named_pipes.stt.asr.sherpa import (
    SherpaOnlineASR,
    SherpaParakeetUnifiedASR,
    _pick,
    cached_snapshot_dir,
    default_tail_ms,
    resolve_repo,
)

SENTENCE = (
    "The quick brown fox jumps over the lazy dog. Please book a table for two at seven."
)
UNIFIED_560 = (
    "csukuangfj2/sherpa-onnx-nemo-parakeet-unified-en-0.6b-int8-streaming-560ms"
)
ZIPFORMER = "csukuangfj/sherpa-onnx-streaming-zipformer-en-2023-06-26"


def test_resolve_aliases():
    assert resolve_repo("nvidia/parakeet-unified-en-0.6b", 560, True) == (
        UNIFIED_560,
        560,
    )
    assert resolve_repo("parakeet-unified-en-0.6b", 1120, False) == (
        "csukuangfj2/sherpa-onnx-nemo-parakeet-unified-en-0.6b-streaming-1120ms",
        1120,
    )
    repo, lat = resolve_repo("nvidia/nemotron-speech-streaming-en-0.6b", None, True)
    assert repo.endswith("-160ms-int8-2026-04-25") and lat == 160
    assert resolve_repo("zipformer-en", None, True)[0] == ZIPFORMER
    assert resolve_repo("some/repo", None, True) == ("some/repo", None)
    with pytest.raises(ValueError):
        resolve_repo("parakeet-unified-en-0.6b", 333, True)


def test_pick_prefers_requested_precision():
    names = [
        "encoder-epoch-99-avg-1-chunk-16-left-128.int8.onnx",
        "encoder-epoch-99-avg-1-chunk-16-left-128.onnx",
        "encoder-epoch-99-avg-1-chunk-16-left-64.onnx",
        "decoder.onnx",
        "tokens.txt",
    ]
    assert _pick(names, "encoder", True).endswith("left-128.int8.onnx")
    assert (
        _pick(names, "encoder", False)
        == "encoder-epoch-99-avg-1-chunk-16-left-128.onnx"
    )
    assert _pick(names, "decoder", True) == "decoder.onnx"  # falls back to fp32
    assert _pick(names, "joiner", True) is None


def test_constructor_is_cheap_and_validates():
    asr = SherpaParakeetUnifiedASR()
    assert asr.repo == UNIFIED_560 and asr.latency_ms == 560
    assert SherpaParakeetUnifiedASR(chunk_ms=240).repo.endswith("streaming-240ms")
    with pytest.raises(ValueError):
        SherpaParakeetUnifiedASR(model="zipformer-en")
    assert SherpaOnlineASR(endpoint=True).emits_eou


def test_tail_pad_defaults_and_silence_credit():
    assert default_tail_ms("nvidia/parakeet-unified-en-0.6b") == 0
    assert default_tail_ms("nemotron-speech-streaming-en-0.6b") == 0
    assert default_tail_ms("zipformer-en") == 400
    assert default_tail_ms("kroko-en") == 600
    assert default_tail_ms("/some/zipformer/dir") == 600
    assert SherpaOnlineASR("kroko-en", tail_pad_ms=100).tail_pad_ms == 100
    asr = SherpaOnlineASR()
    loud = 0.1 * np.ones(1600, np.float32)
    asr._track_quiet(loud)
    assert asr._quiet == 0
    asr._track_quiet(np.concatenate([loud, np.zeros(800, np.float32)]))
    assert asr._quiet == 800
    asr._track_quiet(np.zeros(1280, np.float32))
    assert asr._quiet == 2080
    asr._track_quiet(np.zeros(100, np.float32))  # shorter than one block
    assert asr._quiet == 2180


def test_registry_entry_builds():
    from named_pipes.stt.pipeline import build

    asr = build("asr", "parakeet-unified")
    assert isinstance(asr, SherpaParakeetUnifiedASR)
    assert asr.repo == UNIFIED_560


def _local(repo: str) -> str | None:
    d = cached_snapshot_dir(repo)
    if d is None:
        return None
    names = os.listdir(d)
    ok = any(n.startswith("encoder") and n.endswith(".onnx") for n in names)
    return d if ok and "tokens.txt" in names else None


@pytest.fixture(scope="module")
def wav_path():
    pytest.importorskip("sherpa_onnx")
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


def _words(text: str) -> set[str]:
    return {w.strip(".,!?").lower() for w in text.split()}


def _stream(asr, audio):
    text, deltas = "", 0
    for i in range(0, len(audio), 1280):
        for u in asr.accept(audio[i : i + 1280]):
            assert u.text is None, "greedy transducer output should be append-only"
            text += u.delta
            deltas += 1
    for u in asr.flush():
        text += u.delta
    return text, deltas


def test_real_streaming_zipformer(wav_path):
    """Generic class on the small icefall Zipformer (runs before the 0.6B fixture loads)."""
    from named_pipes.stt.pipeline.audio_io import load_audio

    local = _local(ZIPFORMER)
    if local is None:
        pytest.skip(f"{ZIPFORMER} not in the Hugging Face cache")
    asr = SherpaOnlineASR(model=local, tail_pad_ms=300)
    asr.load()
    try:
        asr.reset()
        text, deltas = _stream(asr, load_audio(wav_path))
        assert deltas >= 3
        assert {"quick", "brown", "fox", "lazy", "table"} <= _words(text), text
    finally:
        asr.close()


@pytest.fixture(scope="module")
def unified(wav_path):
    local = _local(UNIFIED_560)
    if local is None:
        pytest.skip(f"{UNIFIED_560} not in the Hugging Face cache")
    asr = SherpaParakeetUnifiedASR(model=local, tail_pad_ms=300)
    asr.load()
    yield asr
    asr.close()


def test_real_streaming_unified(unified, wav_path):
    from named_pipes.stt.pipeline.audio_io import load_audio

    audio = load_audio(wav_path)
    for _ in range(2):  # second pass checks reset()
        unified.reset()
        text, deltas = _stream(unified, audio)
        assert deltas >= 3
        assert {"quick", "brown", "fox", "lazy", "table"} <= _words(text), text
    unified.reset()
    assert unified.accept(np.zeros(8000, np.float32)) == []


def test_pipeline_parakeet_unified(unified, wav_path, monkeypatch):
    from named_pipes.stt.pipeline import PipelineConfig, VoicePipeline

    # Reuse the module's loaded model instead of loading a second copy.
    monkeypatch.setattr(unified, "load", lambda: None)
    monkeypatch.setattr(unified, "close", lambda: None)
    p = VoicePipeline(
        PipelineConfig(asr="parakeet-unified", vad="energy", turn="silence"),
        components={"asr": unified},
    )
    try:
        stats = p.run_file(wav_path, trailing_silence_ms=1200)
    finally:
        p.close()
    assert len(stats["turns"]) == 1
    turn = stats["turns"][0]
    assert {"the", "quick", "fox", "table"} <= _words(turn["text"]), turn["text"]
    assert turn["first_token_ms"] is not None
