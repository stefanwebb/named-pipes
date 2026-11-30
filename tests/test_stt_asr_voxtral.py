"""VoxtralASR (vendored decoder as a pipeline StreamingASR) against real weights.

The real-model tests skip unless MLX is installed and the 6-bit model is
already in the HF cache. Speech is synthesized with macOS `say`. The token
timing bookkeeping is also tested without weights.
"""

import importlib.util
import shutil
import subprocess

import numpy as np
import pytest
from _stt_timing_helpers import check_timings, replay

from named_pipes.stt.asr.voxtral import TOKEN_S, VoxtralASR

MODEL = "mlx-community/Voxtral-Mini-4B-Realtime-6bit"


def _cached() -> bool:
    if not all(importlib.util.find_spec(m) for m in ("mlx", "mistral_common")):
        return False
    try:
        from huggingface_hub import try_to_load_from_cache

        return isinstance(try_to_load_from_cache(MODEL, "tekken.json"), str)
    except Exception:
        return False


needs_model = [
    pytest.mark.skipif(not _cached(), reason=f"mlx or {MODEL} not available"),
    pytest.mark.skipif(shutil.which("say") is None, reason="needs macOS `say`"),
]


def _model_test(fn):
    for mark in needs_model:
        fn = mark(fn)
    return fn


# ---------------------------------------------------------------------------
# Timing bookkeeping (no weights)
# ---------------------------------------------------------------------------


def _bare(offset_ms=0.0):
    """A VoxtralASR with just the state ``_emit`` needs (no load)."""
    a = VoxtralASR(timing_offset_ms=offset_ms)
    a._prefix_len = 39  # BOS + 32 left-pad + 6 delay tokens
    a._spt = 1280  # 80 ms
    a.reset()
    a._n_in = 16000 * 10
    return a


def test_token_time_from_decoder_position():
    a = _bare()
    out = []
    a._emit(" Hello", 39 + 10, out)  # 10 tokens after the first audio token
    (u,) = out
    (t,) = u.timings
    assert u.delta == t.text == " Hello"
    assert t.start == pytest.approx(0.8) and t.end == pytest.approx(0.8 + TOKEN_S)
    # The offset applies to both ends and clamps at 0.
    b = _bare(offset_ms=-900)
    b._emit(" Hi", 39 + 10, out := [])
    assert out[0].timings[0].start == 0.0
    assert out[0].timings[0].end == pytest.approx(0.0)


def test_blank_token_is_held_and_prepended():
    a = _bare()
    out = []
    a._emit(" At", 39 + 1, out)
    a._emit(" ", 39 + 2, out)  # whitespace-only token: held
    a._emit("7", 39 + 3, out)
    a._emit(" ", 39 + 4, out)  # trailing blank, released by flush
    a._release_ws(out)
    text, timings = replay(out)
    assert text == " At 7 "
    assert [t.text for t in timings] == [" At", " 7", " "]
    assert timings[1].start == pytest.approx(2 * 0.08)  # the blank's time
    check_timings(out[:2], audio_s=10.0)


def test_clock_continues_after_model_eos():
    a = _bare()
    a._n_fed = 3 * 16000  # 3 s consumed by the stream that hit EOS
    a._restart_after_eos([])
    assert a._t_base == 3 * 16000
    out = []
    a._emit(" again", 39, out)
    assert out[0].timings[0].start == pytest.approx(3.0)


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
    if not _cached():
        pytest.skip(f"mlx or {MODEL} not available")
    from named_pipes.stt.pipeline import registry

    a = registry.build("asr", "voxtral")
    a.load()
    return a


def _words(text):
    return {w.strip(".,!?").lower() for w in text.split()}


@_model_test
def test_incremental_accept_and_flush(asr, tmp_path):
    audio = _say(tmp_path, "The quick brown fox jumps over the lazy dog.", "fox")
    asr.reset()
    text = ""
    for i in range(0, len(audio), 1280):
        text += "".join(u.delta for u in asr.accept(audio[i : i + 1280]))
    text += "".join(u.delta for u in asr.flush())
    assert {"quick", "brown", "fox", "lazy", "dog"} <= _words(text)


@_model_test
def test_short_utterance_is_not_dropped(asr, tmp_path):
    # Shorter than the decoder's prefill (~0.5 s of audio after left padding).
    audio = _say(tmp_path, "Yes.", "yes")
    asr.reset()
    out = asr.accept(audio)
    out += asr.flush()
    assert "yes" in _words("".join(u.delta for u in out))


@_model_test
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


@_model_test
def test_real_token_timings(asr, tmp_path):
    audio = _say(tmp_path, "The quick brown fox jumps over the lazy dog.", "t")
    asr.reset()
    ups = []
    for i in range(0, len(audio), 1280):
        ups += asr.accept(audio[i : i + 1280])
    ups += asr.flush()
    text, _ = check_timings(ups, len(audio) / 16000)
    assert {"quick", "fox", "dog"} <= _words(text)
