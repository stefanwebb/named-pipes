"""Qwen3-ForcedAligner (mlx-audio) tests.

The configuration tests need no model. Model tests run only on a Mac with
mlx-audio, the weights already in the Hugging Face cache, and macOS ``say``
for speech with exact word labels.
"""

import numpy as np
import pytest
from _stt_align_helpers import cached, check_contract, start_errors, word_clip

from named_pipes.stt.align.qwen3 import DEFAULT_OFFSETS, ForcedAligner, Qwen3Aligner
from named_pipes.stt.pipeline import registry

REPO = registry.spec("aligner", "qwen3").default_model
WORDS = ["please", "book", "a", "table", "for", "two", "at", "seven", "tonight"]
TEXT = "Please book a table for 2, at 7 tonight."


def test_registry_builds_without_loading():
    al = registry.build("aligner", "qwen3", language="fr")
    assert isinstance(al, Qwen3Aligner) and al.language == "fr"
    assert al.model == REPO and al.max_audio_s == 300
    assert (al.offset_ms, al.end_offset_ms) == DEFAULT_OFFSETS[REPO]
    assert al.available is False


def test_offset_options_override_defaults():
    al = Qwen3Aligner(offset_ms=-15)
    assert (al.offset_ms, al.end_offset_ms) == (-15, -15)
    al = Qwen3Aligner(offset_ms=5, end_offset_ms=30)
    assert (al.offset_ms, al.end_offset_ms) == (5, 30)


def test_forced_aligner_alias_keeps_old_signature():
    al = ForcedAligner("some/model", "German")
    assert al.model == "some/model" and al.language == "German"


def test_empty_text_needs_no_model():
    assert Qwen3Aligner(model="does-not/exist").align(np.zeros(1600), "  ") == []


def test_a_model_that_fails_to_load_leaves_the_aligner_unavailable(monkeypatch):
    pytest.importorskip("mlx_audio")
    # The old import path, kept for compatibility, must still work.
    from named_pipes.stt.aligner import ForcedAligner as LegacyForcedAligner

    def boom(*a, **k):
        raise RuntimeError("no such model")

    monkeypatch.setattr("mlx_audio.stt.utils.load_model", boom)
    aligner = LegacyForcedAligner(model_id="does-not-exist/nope")
    assert aligner.available is False
    with pytest.raises(RuntimeError):
        aligner.load()
    assert aligner.available is False


@pytest.fixture(scope="module")
def clip():
    pytest.importorskip("mlx_audio")
    if not cached(REPO, "model.safetensors"):
        pytest.skip(f"{REPO} not in the Hugging Face cache (hf download {REPO})")
    return word_clip(WORDS, gaps=[0.12, 0.2, 0.08, 0.15, 0.1, 0.6, 0.15, 0.1])


@pytest.fixture(scope="module")
def aligner(clip):
    al = registry.build("aligner", "qwen3")
    al.load()
    yield al
    al.close()


def test_aligns_written_text_to_spoken_words(aligner, clip):
    audio, labels = clip
    words = aligner.align(audio, TEXT)
    check_contract(words, TEXT, len(audio) / 16000)
    err = start_errors(words, labels)
    assert np.median(np.abs(err)) < 0.06, err
    assert np.max(np.abs(err)) < 0.3, err


def test_repair_off_is_stock_mlx_audio(aligner, clip):
    audio, _ = clip
    aligner.repair = False
    try:
        words = aligner.align(audio, TEXT)
    finally:
        aligner.repair = True
    assert [w.word for w in words] == TEXT.split()
    assert aligner.last_repaired == []


def test_normalize_spells_numbers_and_maps_back(aligner, clip):
    audio, labels = clip
    aligner.normalize = True
    try:
        words = aligner.align(audio, TEXT)
    finally:
        aligner.normalize = False
    check_contract(words, TEXT, len(audio) / 16000)
    assert np.median(np.abs(start_errors(words, labels))) < 0.06
