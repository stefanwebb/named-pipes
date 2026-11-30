"""CTC forced-aligner tests (wav2vec2-base-960h and MMS-FA).

Model tests need ``transformers`` + ``torch``, the weights already in the
Hugging Face cache, and macOS ``say`` for speech with exact word labels. The
decoding logic is covered without a model in ``test_stt_align_postprocess``.
"""

import numpy as np
import pytest
from _stt_align_helpers import cached, check_contract, start_errors, word_clip

from named_pipes.stt.align.ctc import CTCAligner
from named_pipes.stt.pipeline import registry

WORDS = ["the", "meeting", "starts", "at", "nine", "thirty", "in", "room", "twelve"]
TEXT = "The meeting starts at 9:30 — in room 12."
GAPS = [0.1, 0.15, 0.2, 0.1, 0.08, 0.6, 0.12, 0.15]


def test_registry_entries_build_without_loading():
    en = registry.build("aligner", "ctc-en")
    mms = registry.build("aligner", "mms", language="ru")
    assert isinstance(en, CTCAligner) and not en.romanize
    assert isinstance(mms, CTCAligner) and mms.romanize and mms.language == "ru"
    assert en.max_audio_s is None
    assert (en.offset_ms, en.end_offset_ms) == (-40.0, 100.0)


def _expected(labels):
    """Labels per transcript word: '9:30' spans 'nine thirty', '—' is silent."""
    by = {w: (s, e) for w, s, e in labels}
    return [
        ("The", *by["the"]),
        ("meeting", *by["meeting"]),
        ("starts", *by["starts"]),
        ("at", *by["at"]),
        ("9:30", by["nine"][0], by["thirty"][1]),
        ("in", *by["in"]),
        ("room", *by["room"]),
        ("12.", *by["twelve"]),
    ]


@pytest.fixture(scope="module")
def clip():
    return word_clip(WORDS, gaps=GAPS)


@pytest.mark.parametrize("name", ["ctc-en", "mms"])
def test_aligns_written_text_to_spoken_words(name, clip):
    pytest.importorskip("transformers")
    pytest.importorskip("torch")
    repo = registry.spec("aligner", name).default_model
    if not cached(repo, "model.safetensors") or not cached(repo, "vocab.json"):
        pytest.skip(f"{repo} not in the Hugging Face cache (hf download {repo})")
    if name == "mms":
        pytest.importorskip("uroman")
    audio, labels = clip
    al = registry.build("aligner", name)
    al.load()
    try:
        words = al.align(audio, TEXT)
        check_contract(words, TEXT, len(audio) / 16000)
        assert words[5].start == words[5].end  # "—" is not timed
        spoken = [w for w in words if w.word != "—"]
        err = start_errors(spoken, _expected(labels))
        assert np.median(np.abs(err)) < 0.05, err
        assert np.max(np.abs(err)) < 0.2, err

        # Long audio goes through windowed emissions and gives the same times.
        al.window_s, al.context_s = 2.0, 1.0
        windowed = al.align(audio, TEXT)
        diff = [abs(a.start - b.start) for a, b in zip(words, windowed, strict=True)]
        assert max(diff) <= 0.06, diff
    finally:
        al.close()
