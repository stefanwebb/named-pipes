"""p99lab turn-1-mini streaming turn detector.

Needs onnxruntime and the ONNX step graph in the Hugging Face cache (the torch
comparison also needs the ``p99turn`` wheel and ``turn-1-mini-v2.safetensors``);
speech tests need macOS ``say``. Everything skips cleanly otherwise. Pre-fetch::

    huggingface-cli download p99lab/turn-1-mini onnx/turn-1-mini.step.onnx turn-1-mini-v2.safetensors config.json
"""

from __future__ import annotations

import itertools
import shutil
import subprocess

import numpy as np
import pytest

from named_pipes.stt.turn import turn1

COMPLETE = "Thanks, that's all I needed."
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


def test_calibrate_maps_threshold_to_half():
    assert turn1.calibrate(0.36, 0.36) == pytest.approx(0.5)
    assert turn1.calibrate(0.0, 0.36) == 0.0
    assert turn1.calibrate(1.0, 0.36) == pytest.approx(1.0)
    assert turn1.calibrate(0.2, None) == 0.2
    xs = np.linspace(0, 1, 101)
    ys = [turn1.calibrate(x, 0.2) for x in xs]
    assert all(b >= a for a, b in itertools.pairwise(ys))


def test_rejects_unknown_backend_and_variant():
    with pytest.raises(ValueError):
        turn1.Turn1Mini(backend="coreml")
    with pytest.raises(ValueError):
        turn1.Turn1Mini(variant="fp8")


@pytest.fixture(scope="module")
def det():
    pytest.importorskip("onnxruntime")
    _cached(turn1.REPO, turn1.ONNX_VARIANTS["float32"])
    d = turn1.Turn1Mini()
    d.load()
    return d


def test_streaming_is_chunk_size_invariant(det):
    rng = np.random.default_rng(0)
    audio = (rng.standard_normal(16000 * 2) * 0.05).astype(np.float32)
    det.reset()
    det.observe(audio)
    one = np.array(det.eot_history)
    det.reset()
    for i in range(0, len(audio), 512):
        det.observe(audio[i : i + 512])
    many = np.array(det.eot_history)
    assert len(one) == len(many) == (len(audio) // turn1.STEP) * 8
    np.testing.assert_allclose(one, many, atol=1e-6)


def test_peek_does_not_advance_state(det):
    rng = np.random.default_rng(1)
    audio = (rng.standard_normal(turn1.STEP * 3) * 0.05).astype(np.float32)
    det.reset()
    det.observe(audio)
    ref = np.array(det.eot_history)
    det.reset()
    for i in range(0, len(audio), 1024):
        det.observe(audio[i : i + 1024])
        det.predict(np.zeros(0, np.float32), "")  # padded peek between step boundaries
    np.testing.assert_allclose(np.array(det.eot_history), ref, atol=1e-6)


def test_no_opinion_before_first_frame(det):
    det.reset()
    assert det.predict(np.zeros(0, np.float32), "") is None
    det.observe(np.zeros(100, np.float32))
    assert det.predict(np.zeros(0, np.float32), "") is None


def _score_after(det, audio):
    det.reset()
    for i in range(0, len(audio), 512):
        det.observe(audio[i : i + 512])
    return det.raw_score()


def test_complete_scores_higher_than_incomplete(det, tmp_path):
    p_c = _score_after(det, _say(COMPLETE, tmp_path, silence_ms=500))
    p_i = _score_after(det, _say(INCOMPLETE, tmp_path, silence_ms=500))
    assert p_c > p_i + 0.2


def test_torch_backend_matches_onnx_and_exposes_interruption(det, tmp_path):
    pytest.importorskip("p99turn")
    pytest.importorskip("torch")
    _cached(turn1.REPO, "turn-1-mini-v2.safetensors")
    t = turn1.Turn1Mini(backend="torch")
    t.load()
    audio = _say(COMPLETE, tmp_path)
    det.reset()
    det.observe(audio)
    t.observe(audio)
    a, b = np.array(det.eot_history), np.array(t.eot_history)
    assert len(a) == len(b) > 0
    assert np.abs(a - b).max() < 1e-3
    assert t.last_interrupt_prob is not None and 0.0 <= t.last_interrupt_prob <= 1.0
    assert t.last_vad_prob is not None


def test_pipeline_holds_mid_sentence_pause(det, tmp_path):
    """A 700 ms pause after "um" must not end the turn; the final silence must."""
    from named_pipes.stt.pipeline.base import StreamingASR
    from named_pipes.stt.pipeline.engine import PipelineConfig, VoicePipeline

    class NoASR(StreamingASR):
        def accept(self, audio):
            return []

        def flush(self):
            return []

    first = _say(INCOMPLETE, tmp_path, silence_ms=700)
    second = _say("one two, three four.", tmp_path, silence_ms=1500)
    audio = np.concatenate([first, second])
    pipe = VoicePipeline(
        PipelineConfig(vad="energy"), components={"asr": NoASR(), "turn": det}
    )
    turns = pipe.run_file(audio)["turns"]
    assert len(turns) == 1
    assert turns[0]["reason"] == "turn_model"
    assert turns[0]["endpoint_ms"] < 1000


def test_registry_builds_turn1():
    from named_pipes.stt.pipeline import registry

    d = registry.build("turn", "turn-1-mini")
    assert isinstance(d, turn1.Turn1Mini) and d.poll_during_pause
