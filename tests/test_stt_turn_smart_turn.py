"""Smart Turn v3.2 turn detectors (ONNX + MLX).

Feature tests run anywhere numpy is installed (plus transformers for the
reference comparison). Model tests need onnxruntime / mlx-audio and the weights
already in the Hugging Face cache, and macOS ``say`` to synthesise speech; they
skip otherwise. Pre-fetch with::

    huggingface-cli download pipecat-ai/smart-turn-v3 smart-turn-v3.2-cpu.onnx smart-turn-v3.2-gpu.onnx
    huggingface-cli download mlx-community/smart-turn-v3
"""

from __future__ import annotations

import shutil
import subprocess

import numpy as np
import pytest

from named_pipes.stt.turn import smart_turn as st

COMPLETE = "Can you book me a table for two at seven tonight?"
INCOMPLETE = "My number is five five five, um"


def _say(text: str, tmp_path, silence_ms: int = 300) -> np.ndarray:
    if shutil.which("say") is None:
        pytest.skip("macOS `say` not available")
    sf = pytest.importorskip("soundfile")
    path = tmp_path / "x.wav"
    subprocess.run(
        [
            "say",
            "-o",
            str(path),
            "--file-format=WAVE",
            "--data-format=LEI16@16000",
            text,
        ],
        check=True,
    )
    a, sr = sf.read(path, dtype="float32")
    assert sr == 16000
    nz = np.nonzero(np.abs(a) > 1e-3)[0]
    a = a[max(0, nz[0] - 800) : nz[-1] + 160]
    return np.concatenate(
        [np.zeros(3200, np.float32), a, np.zeros(16 * silence_ms, np.float32)]
    )


def _cached(repo: str, filename: str) -> str:
    hub = pytest.importorskip("huggingface_hub")
    try:
        return hub.hf_hub_download(repo, filename, local_files_only=True)
    except Exception:  # noqa: BLE001 - any cache miss means skip
        pytest.skip(f"{repo}/{filename} not in the Hugging Face cache")


# ---------------------------------------------------------------------------
# Features (no weights)
# ---------------------------------------------------------------------------


def test_pad_or_truncate_keeps_the_end_and_pads_the_front():
    short = np.ones(1000, np.float32)
    out = st.pad_or_truncate(short)
    assert out.shape == (st.N_SAMPLES,)
    assert np.all(out[:-1000] == 0) and np.all(out[-1000:] == 1)
    long = np.arange(st.N_SAMPLES + 500, dtype=np.float32)
    assert np.array_equal(st.pad_or_truncate(long), long[500:])


def test_feature_shape():
    f = st.whisper_log_mel(
        np.random.default_rng(0).standard_normal(16000).astype(np.float32) * 0.1
    )
    assert f.shape == (1, 80, 800) and f.dtype == np.float32


def test_mel_filters_match_transformers():
    audio_utils = pytest.importorskip("transformers.audio_utils")
    ref = audio_utils.mel_filter_bank(
        num_frequency_bins=201,
        num_mel_filters=80,
        min_frequency=0.0,
        max_frequency=8000.0,
        sampling_rate=16000,
        norm="slaney",
        mel_scale="slaney",
    )
    np.testing.assert_allclose(st.mel_filter_bank(), ref, rtol=1e-6, atol=1e-9)


@pytest.mark.parametrize("seconds", [0.7, 3.0, 10.0])
def test_features_match_official_whisper_extractor(seconds):
    pytest.importorskip("transformers")
    rng = np.random.default_rng(1)
    t = np.arange(int(seconds * 16000)) / 16000
    audio = 0.3 * np.sin(2 * np.pi * 220 * t) * (
        1 + np.sin(2 * np.pi * 3 * t)
    ) + 0.01 * rng.standard_normal(len(t))
    audio = audio.astype(np.float32)
    ref = st._HFFeatures()(audio)
    ours = st.whisper_log_mel(audio)
    assert ours.shape == ref.shape == (1, 80, 800)
    assert np.abs(ours - ref).max() < 1e-4


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def onnx_cpu():
    pytest.importorskip("onnxruntime")
    _cached(st.REPO, st.VARIANTS["cpu"])
    det = st.SmartTurn(variant="cpu")
    det.load()
    return det


@pytest.fixture(scope="module")
def onnx_gpu():
    pytest.importorskip("onnxruntime")
    _cached(st.REPO, st.VARIANTS["gpu"])
    det = st.SmartTurn(variant="gpu")
    det.load()
    return det


@pytest.fixture(scope="module")
def mlx_det():
    pytest.importorskip("mlx_audio.vad")
    _cached(st.MLX_REPO, "model.safetensors")
    det = st.SmartTurnMLX()
    det.load()
    return det


def test_smart_turn_onnx_separates_complete_from_incomplete(onnx_cpu, tmp_path):
    p_c = onnx_cpu.predict(_say(COMPLETE, tmp_path), "")
    p_i = onnx_cpu.predict(_say(INCOMPLETE, tmp_path), "")
    assert 0.0 <= p_i <= 1.0 and 0.0 <= p_c <= 1.0
    assert p_c > 0.5 > p_i
    assert onnx_cpu.last_latency_ms is not None


def test_smart_turn_ignores_audio_older_than_8s(onnx_cpu, tmp_path):
    a = _say(COMPLETE, tmp_path)
    noisy_prefix = (
        np.random.default_rng(0).standard_normal(5 * 16000).astype(np.float32) * 0.2
    )
    padded = np.concatenate(
        [noisy_prefix, np.zeros(st.N_SAMPLES - len(a), np.float32), a]
    )
    assert len(padded) > st.N_SAMPLES
    assert onnx_cpu.predict(padded, "") == pytest.approx(
        onnx_cpu.predict(a, ""), abs=1e-5
    )


def test_empty_window_has_no_opinion(onnx_cpu):
    assert onnx_cpu.predict(np.zeros(0, np.float32), "") is None


def test_mlx_port_tracks_onnx_fp32(onnx_gpu, mlx_det, tmp_path):
    for text in (COMPLETE, INCOMPLETE):
        a = _say(text, tmp_path)
        assert mlx_det.predict(a, "") == pytest.approx(
            onnx_gpu.predict(a, ""), abs=0.05
        )


def test_registry_builds_smart_turn():
    from named_pipes.stt.pipeline import registry

    det = registry.build("turn", "smart-turn")
    assert (
        isinstance(det, st.SmartTurn)
        and det.window_s == 8.0
        and not det.poll_during_pause
    )
    det = registry.build("turn", "smart-turn-mlx")
    assert isinstance(det, st.SmartTurnMLX)
