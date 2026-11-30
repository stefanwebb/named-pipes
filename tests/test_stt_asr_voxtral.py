"""VoxtralASR (vendored decoder as a pipeline StreamingASR) against real weights.

Skips unless MLX is installed and the 6-bit model is already in the HF cache.
Speech is synthesized with macOS `say`.
"""

import shutil
import subprocess

import numpy as np
import pytest

pytest.importorskip("mlx")
pytest.importorskip("mistral_common")

MODEL = "mlx-community/Voxtral-Mini-4B-Realtime-6bit"


def _cached() -> bool:
    try:
        from huggingface_hub import try_to_load_from_cache

        return isinstance(try_to_load_from_cache(MODEL, "tekken.json"), str)
    except Exception:
        return False


pytestmark = [
    pytest.mark.skipif(not _cached(), reason=f"{MODEL} not in HF cache"),
    pytest.mark.skipif(shutil.which("say") is None, reason="needs macOS `say`"),
]


def _say(tmp_path, text, name):
    import soundfile as sf

    path = tmp_path / f"{name}.wav"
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
    audio, sr = sf.read(str(path), dtype="float32")
    assert sr == 16000
    return audio


@pytest.fixture(scope="module")
def asr():
    from named_pipes.stt.pipeline import registry

    a = registry.build("asr", "voxtral")
    a.load()
    return a


def _words(text):
    return {w.strip(".,!?").lower() for w in text.split()}


def test_incremental_accept_and_flush(asr, tmp_path):
    audio = _say(tmp_path, "The quick brown fox jumps over the lazy dog.", "fox")
    asr.reset()
    text = ""
    for i in range(0, len(audio), 1280):
        text += "".join(u.delta for u in asr.accept(audio[i : i + 1280]))
    text += "".join(u.delta for u in asr.flush())
    assert {"quick", "brown", "fox", "lazy", "dog"} <= _words(text)


def test_short_utterance_is_not_dropped(asr, tmp_path):
    # Shorter than the decoder's prefill (~0.5 s of audio after left padding).
    audio = _say(tmp_path, "Yes.", "yes")
    asr.reset()
    out = asr.accept(audio)
    out += asr.flush()
    assert "yes" in _words("".join(u.delta for u in out))


def test_pipeline_two_turns(asr, tmp_path):
    from named_pipes.stt.pipeline import PipelineConfig, VoicePipeline

    a = _say(tmp_path, "The quick brown fox jumps over the lazy dog.", "a")
    b = _say(tmp_path, "Please book a table for two.", "b")
    z = lambda s: np.zeros(int(16000 * s), np.float32)
    audio = np.concatenate([z(0.5), a, z(1.5), b, z(1.5)])
    pipe = VoicePipeline(
        PipelineConfig(vad="energy", turn="silence"), components={"asr": asr}
    )
    stats = pipe.run_file(audio)
    texts = [t["text"] for t in stats["turns"]]
    assert len(texts) == 2
    assert "fox" in _words(texts[0]) and "table" in _words(texts[1])
    assert stats["rtf"] < 1.0
