"""Tests for ``asr:parakeet-eou`` (Parakeet Realtime EOU 120M on mlx-audio).

Control-token handling is tested without weights. The real-model tests skip
unless mlx-audio is installed, the ``.nemo`` (or a converted copy) is already
cached, and macOS ``say`` is available.
"""

from __future__ import annotations

import shutil
import subprocess
import types

import numpy as np
import pytest
from _stt_timing_helpers import check_timings

from named_pipes.stt.asr.parakeet_eou import DEFAULT_MODEL, ParakeetEOUASR, _cache_root

NEMO_FILE = "parakeet_realtime_eou_120m-v1.nemo"
SENTENCE = (
    "The quick brown fox jumps over the lazy dog. Please book a table for two at seven."
)


def test_control_tokens_become_eou_flag():
    asr = ParakeetEOUASR()
    sess = types.SimpleNamespace(
        model=types.SimpleNamespace(blank_id=1026),
        _last_token=5,
        _hidden="h",
        _prediction="p",
    )
    out, eou = asr._filter_deltas(["the", " end", "<EOU>"], sess)
    assert out == ["the", " end"] and eou
    # Predictor restarted after the EOU.
    assert (
        sess._last_token == 1026 and sess._hidden is None and sess._prediction is None
    )
    out, eou = asr._filter_deltas(["<EOB>"], sess)
    assert out == [] and eou
    out, eou = asr._filter_deltas([" more"], sess)
    assert out == [" more"] and not eou


def test_control_tokens_dropped_with_their_times():
    asr = ParakeetEOUASR()
    sess = types.SimpleNamespace(model=types.SimpleNamespace(blank_id=1026))
    toks = [("the", 0.1, 0.2), (" end", 0.3, 0.4), ("<EOU>", 0.9, 1.0), (" ", 1.0, 1.1)]
    out, eou = asr._filter_tokens(toks, sess)
    assert eou and out == [("the", 0.1, 0.2), (" end", 0.3, 0.4), (" ", 1.0, 1.1)]
    assert asr.timing_offset_ms == -370.0  # calibrated default
    assert ParakeetEOUASR(timing_offset_ms=0).timing_offset_ms == 0.0


def test_defaults():
    asr = ParakeetEOUASR(language="fr")  # language is ignored (English-only)
    assert asr.model == DEFAULT_MODEL
    assert asr.emits_eou and asr.latency_ms == 160
    assert asr.language is None


def _available() -> bool:
    if (
        _cache_root(None)
        / "nvidia--parakeet_realtime_eou_120m-v1-bfloat16"
        / "config.json"
    ).exists():
        return True
    try:
        from huggingface_hub import try_to_load_from_cache
    except ImportError:
        return False
    return isinstance(try_to_load_from_cache(DEFAULT_MODEL, NEMO_FILE), str)


@pytest.fixture(scope="module")
def speech():
    if shutil.which("say") is None:
        pytest.skip("macOS `say` not available")
    pytest.importorskip("mlx_audio")
    if not _available():
        pytest.skip(f"{DEFAULT_MODEL} not in the Hugging Face cache")
    import tempfile

    from named_pipes.stt.pipeline.audio_io import load_audio

    with tempfile.TemporaryDirectory() as d:
        path = f"{d}/fox.wav"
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
        return load_audio(path)


@pytest.fixture(scope="module")
def asr(speech):
    pytest.importorskip("torch")  # only needed for the first conversion
    pytest.importorskip("yaml")
    a = ParakeetEOUASR()
    a.load()
    return a


def test_real_streaming_transcript_and_eou(asr, speech):
    # Trailing silence with a faint noise floor lets the model decide EOU itself.
    rng = np.random.default_rng(0)
    audio = np.concatenate([speech, np.zeros(32000, np.float32)])
    audio = audio + rng.normal(0, 3e-4, audio.size).astype(np.float32)
    for _ in range(2):  # second pass exercises reset()
        asr.reset()
        text, eou_at = "", None
        for i in range(0, len(audio), 1280):
            for u in asr.accept(audio[i : i + 1280]):
                text += u.delta
                if u.eou and eou_at is None:
                    eou_at = i / 16000
        for u in asr.flush():
            text += u.delta
        assert "<" not in text
        words = text.split()
        for w in ("quick", "brown", "fox", "lazy", "dog", "table", "seven"):
            assert w in words, text
        assert eou_at is not None and eou_at > len(speech) / 16000 - 0.5


def test_real_pipeline_asr_eou_turn(asr, speech):
    from named_pipes.stt.pipeline import PipelineConfig, VoicePipeline

    pipe = VoicePipeline(
        PipelineConfig(asr="parakeet-eou", vad="energy", turn="asr-eou"),
        components={"asr": asr},
    )
    stats = pipe.run_file(speech, trailing_silence_ms=3000)
    assert stats["turns"], stats
    turn = stats["turns"][0]
    assert turn["reason"] == "asr_eou", turn
    assert "fox" in turn["text"]


def test_real_token_timings(asr, speech):
    asr.reset()
    ups = []
    for i in range(0, len(speech), 1280):
        ups += asr.accept(speech[i : i + 1280])
    ups += asr.flush()
    assert asr.emits_timings
    text, _ = check_timings(ups, len(speech) / 16000)
    assert "fox" in text.split()
