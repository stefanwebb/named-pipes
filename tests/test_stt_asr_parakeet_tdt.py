"""Tests for ``asr:parakeet-tdt`` (Parakeet TDT 0.6B via parakeet-mlx).

The real-model tests skip unless parakeet-mlx is installed, the weights are
already in the Hugging Face cache, and macOS ``say`` is available.
"""

from __future__ import annotations

import shutil
import subprocess
import types

import pytest
from _stt_timing_helpers import check_timings

from named_pipes.stt.asr.parakeet_tdt import ParakeetTDTASR

REPO = "mlx-community/parakeet-tdt-0.6b-v3"
SENTENCE = (
    "The quick brown fox jumps over the lazy dog. Please book a table for two at seven."
)


def test_options_and_validation():
    asr = ParakeetTDTASR(context_size=[128, 32], chunk_ms=320)
    assert asr.model == REPO
    assert asr.context_size == (128, 32)
    assert asr.latency_ms == 320
    assert not asr.emits_eou
    with pytest.raises(ValueError):
        ParakeetTDTASR(mode="bogus")


def test_join():
    assert ParakeetTDTASR._join("a b", " c ") == "a b c"
    assert ParakeetTDTASR._join("", "c") == "c"
    assert ParakeetTDTASR._join("a", "") == "a"


def test_timings_cover_committed_and_current_tokens():
    asr = ParakeetTDTASR(timing_offset_ms=-100)
    asr._audio_len = 16000 * 3
    asr._committed_toks = [(" Hello", 0.2, 0.5), (" world.", 0.6, 0.9)]
    asr._cur_toks = [(" Ag", 1.5, 1.6), ("ain", 1.6, 1.8)]
    got = asr._timings("Hello world. Again")
    assert [t.text for t in got] == ["Hello", " world.", " Ag", "ain"]
    assert got[0].start == pytest.approx(0.1) and got[-1].end == pytest.approx(1.7)


def test_stream_tokens_map_mel_frames_back_to_audio():
    asr = ParakeetTDTASR(timing_offset_ms=0)
    asr._m = types.SimpleNamespace(
        preprocessor_config=types.SimpleNamespace(hop_length=160, sample_rate=16000),
        encoder_config=types.SimpleNamespace(subsampling_factor=8),
    )
    # Two add_audio calls: the first produced mel frames 0-64 from sample 0,
    # the second starts at mel 65 but at sample 10240 (one centring frame).
    asr._mel_segs = [(0, 0), (65, 10240)]
    tok = types.SimpleNamespace(text=" a", start=0.0, end=0.08)
    ((text, t0, t1),) = asr._stream_toks([tok], frame0=9)  # mel 72
    assert text == " a"
    assert t0 == pytest.approx(0.64 + 7 * 0.01)
    assert t1 == pytest.approx(t0 + 0.08)
    ((_, t0, _),) = asr._stream_toks([tok], frame0=2)  # mel 16, first call
    assert t0 == pytest.approx(0.16)


def _cached() -> bool:
    try:
        from huggingface_hub import try_to_load_from_cache
    except ImportError:
        return False
    return isinstance(try_to_load_from_cache(REPO, "model.safetensors"), str)


@pytest.fixture(scope="module")
def speech():
    pytest.importorskip("parakeet_mlx")
    if shutil.which("say") is None:
        pytest.skip("macOS `say` not available")
    if not _cached():
        pytest.skip(f"{REPO} not in the Hugging Face cache")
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


def _words(text: str) -> set[str]:
    return {w.strip(".,!?").lower() for w in text.split()}


@pytest.fixture(scope="module")
def loaded(speech):
    """One set of weights for the module; modes share them (see _with_mode)."""
    asr = ParakeetTDTASR()
    asr.load()
    yield asr
    import gc

    import mlx.core as mx

    asr.close()
    gc.collect()
    mx.clear_cache()


def _with_mode(base: ParakeetTDTASR, mode: str) -> ParakeetTDTASR:
    asr = ParakeetTDTASR(model=base.model, mode=mode)
    asr._m, asr._mx, asr._get_logmel = base._m, base._mx, base._get_logmel
    if mode == "stream":
        # load() switches the encoder to local attention for stream mode;
        # do that here and restore full attention afterwards.
        asr._m.encoder.set_attention_model("rel_pos_local_attn", asr.context_size)
    asr.reset()
    return asr


@pytest.mark.parametrize("mode", ["rerun", "stream"])
def test_real_transcript_with_revisions(mode, speech, loaded):
    asr = _with_mode(loaded, mode)
    try:
        _check_transcript(asr, speech)
    finally:
        if mode == "stream":
            asr._m.encoder.set_attention_model("rel_pos")


def _check_transcript(asr, speech):
    for _ in range(2):  # second pass exercises reset()
        asr.reset()
        text, n_updates = "", 0
        for i in range(0, len(speech), 1280):
            for u in asr.accept(speech[i : i + 1280]):
                assert u.text is not None and u.delta == ""
                text = u.text
                n_updates += 1
        assert n_updates > 1  # partial hypotheses before the end
        for u in asr.flush():
            text = u.text
        got = _words(text)
        for w in ("quick", "brown", "fox", "lazy", "dog", "table", "seven"):
            assert w in got, text


@pytest.mark.parametrize("mode", ["rerun", "stream"])
def test_real_token_timings(mode, speech, loaded):
    asr = _with_mode(loaded, mode)
    try:
        asr.reset()
        ups = []
        for i in range(0, len(speech), 1280):
            ups += asr.accept(speech[i : i + 1280])
        ups += asr.flush()
        text, _ = check_timings(ups, len(speech) / 16000)
        assert {"quick", "fox", "dog"} <= _words(text)
    finally:
        if mode == "stream":
            asr._m.encoder.set_attention_model("rel_pos")
