"""Model-free tests for forced-aligner post-processing and CTC decoding."""

import builtins
import itertools

import numpy as np
import pytest

from named_pipes.stt.align import postprocess as pp
from named_pipes.stt.align.ctc import CTCAligner, target_spans, viterbi_numpy
from named_pipes.stt.pipeline.base import WordTiming as W

# ---------------------------------------------------------------------------
# Normalisation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("word", "pieces"),
    [
        ("Hello,", ["hello"]),
        ("don't", ["don't"]),
        ("—", []),
        ("...", []),
        ("twenty-one", ["twenty", "one"]),
        ("25%", ["twenty", "five", "percent"]),
        ("$5", ["five", "dollars"]),
        ("&", ["and"]),
        ("9:30", ["nine", "thirty"]),
        ("1,000", ["one", "thousand"]),
        ("3.5", ["three", "point", "five"]),
        ("2nd", ["second"]),
        ("21st", ["twenty", "first"]),
        ("1999", ["nineteen", "ninety", "nine"]),
    ],
)
def test_normalize_word(word, pieces):
    assert pp.normalize_word(word) == pieces


def test_builtin_english_numbers_without_num2words(monkeypatch):
    real_import = builtins.__import__

    def no_num2words(name, *a, **k):
        if name == "num2words":
            raise ImportError(name)
        return real_import(name, *a, **k)

    monkeypatch.setattr(builtins, "__import__", no_num2words)
    assert pp.number_to_words("0") == "zero"
    assert pp.number_to_words("115") == "one hundred fifteen"
    assert pp.number_to_words("2026") == "two thousand twenty six"
    assert pp.number_to_words("1905") == "nineteen oh five"
    assert pp.number_to_words("1900") == "nineteen hundred"
    assert pp.number_to_words("3rd") == "third"
    assert pp.number_to_words("40th") == "fortieth"
    assert pp.number_to_words("1000000") == "one million"
    assert pp.number_to_words("7", "fr") is None  # no built-in French
    assert pp.number_to_words("abc") is None


def test_numbers_can_be_left_alone():
    assert pp.normalize_word("R2D2", numbers=False) == ["rd"]


def test_romanize_strips_accents_without_uroman(monkeypatch):
    real_import = builtins.__import__

    def no_uroman(name, *a, **k):
        if name == "uroman":
            raise ImportError(name)
        return real_import(name, *a, **k)

    monkeypatch.setattr(builtins, "__import__", no_uroman)
    assert pp.normalize_word("Café", romanize_text=True) == ["cafe"]


def test_language_codes():
    assert pp.iso639_1("English") == "en"
    assert pp.iso639_1("en-GB") == "en"
    assert pp.iso639_1("deu") == "de"
    assert pp.iso639_3("fr") == "fra"
    assert pp.iso639_3(None) is None


# ---------------------------------------------------------------------------
# Units → words
# ---------------------------------------------------------------------------


def test_assign_units_skips_punctuation_and_splits_cjk():
    words = ["Hello,", "world!", "—", "東京"]
    assert pp.assign_units(words, ["Hello", "world", "東", "京"]) == [0, 1, 3, 3]


def test_merge_units_spans_words_and_reports_missing():
    words = ["twenty-five", "—", "cats"]
    out, missing = pp.merge_units(
        words, [0, 0, 2], [(0.1, 0.3), (0.3, 0.6), (0.8, 1.0)]
    )
    assert out == [W("twenty-five", 0.1, 0.6), W("—", 0.6, 0.6), W("cats", 0.8, 1.0)]
    assert missing == [1]


# ---------------------------------------------------------------------------
# Repair
# ---------------------------------------------------------------------------


def _words(spans, names=None):
    names = names or [f"w{i}" for i in range(len(spans))]
    return [W(n, s, e) for n, (s, e) in zip(names, spans, strict=True)]


def test_clean_alignment_is_untouched():
    ws = _words([(0.5, 0.8), (0.9, 1.2), (1.3, 1.5)], ["the", "quick", "fox"])
    out, changed = pp.repair_timings(ws, duration=3.0)
    assert out == ws and changed == []


def test_jumped_word_is_laid_out_between_neighbours():
    names = ["the", "quick", "brown", "fox", "jumps"]
    ws = _words([(0.5, 0.7), (0.8, 1.1), (4.0, 4.3), (1.5, 1.8), (1.9, 2.3)], names)
    out, changed = pp.repair_timings(ws, duration=5.0)
    assert changed == [2]
    assert out[1].end <= out[2].start <= out[2].end <= out[3].start
    assert [w.word for w in out] == names


def test_collapsed_word_keeps_its_start():
    ws = _words([(0.5, 0.8), (1.2, 1.2), (1.8, 2.1)], ["the", "river", "bank"])
    out, changed = pp.repair_timings(ws, duration=3.0)
    assert changed == [1]
    assert out[1].start == pytest.approx(1.2)
    assert 1.2 + 0.2 < out[1].end <= 1.8


def test_end_before_start_counts_as_collapsed():
    ws = _words([(0.5, 0.8), (1.2, 1.0), (1.8, 2.1)], ["a", "tea", "please"])
    out, changed = pp.repair_timings(ws, duration=3.0)
    assert changed == [1] and out[1].start == pytest.approx(1.2)
    assert out[1].end > out[1].start


def test_first_word_dragged_to_clip_start_is_pulled_in():
    ws = _words([(0.0, 0.8), (0.9, 1.3)], ["send", "the"])
    out, changed = pp.repair_timings(ws, duration=2.0)
    assert changed == [0]
    assert out[0].end == pytest.approx(0.8)
    assert 0.4 < out[0].start < 0.8


def test_overlong_word_is_cut_from_the_dragged_side():
    # "fox" runs into "jumps", so its end is the dragged boundary.
    ws = _words([(0.5, 0.8), (0.9, 4.0), (4.0, 4.3)], ["brown", "fox", "jumps"])
    out, changed = pp.repair_timings(ws, duration=5.0)
    assert changed == [1]
    assert out[1].start == pytest.approx(0.9)
    assert out[1].end == pytest.approx(0.9 + pp.max_word_duration("fox"))


def test_spoken_length_reads_numbers():
    assert pp.spoken_len("9:30") == len("ninethirty")
    assert pp.max_word_duration("9:30") > 1.1  # a correct 1.1 s "nine thirty"


def test_punctuation_tokens_are_zero_length_and_never_repaired():
    ws = _words([(0.5, 0.8), (0.0, 3.0), (1.0, 1.3)], ["hi", "—", "there"])
    out, changed = pp.repair_timings(ws, duration=3.0)
    assert out[1] == W("—", 0.8, 0.8)
    assert changed == []


def test_suspects_are_relaid_using_audio_energy():
    sr = 16000
    audio = np.zeros(3 * sr, np.float32)
    rng = np.random.default_rng(0)
    audio[int(1.6 * sr) : int(2.0 * sr)] = 0.3 * rng.standard_normal(int(0.4 * sr))
    ws = _words([(0.5, 0.8), (0.8, 0.8), (2.5, 2.8)], ["one", "two", "three"])
    out, changed = pp.repair_timings(ws, duration=3.0, suspects=[1], audio=audio)
    assert changed == [1]
    assert 1.5 <= out[1].start <= 1.7 and 1.9 <= out[1].end <= 2.1


def test_overlaps_are_split_and_times_clamped():
    ws = _words([(-0.2, 0.6), (0.5, 3.5)], ["abcdef", "ghijkl"])
    out, _ = pp.repair_timings(ws, duration=3.0)
    assert out[0].start >= 0.0 and out[1].end <= 3.0
    assert out[0].end == pytest.approx(out[1].start)


def test_repair_keeps_count_order_and_spelling_on_garbage():
    rng = np.random.default_rng(1)
    names = ["w", "—", "x,", "9", "y", "z!", "..."]
    for _ in range(50):
        spans = [tuple(sorted(rng.uniform(-1, 6, 2))) for _ in names]
        out, _ = pp.repair_timings(_words(spans, names), duration=5.0)
        assert [w.word for w in out] == names
        for a, b in itertools.pairwise(out):
            assert a.start <= a.end <= b.start + 1e-9
        assert all(0.0 <= w.start <= w.end <= 5.0 for w in out)


def test_speech_mask_rejects_implausible_envelopes():
    assert pp.speech_mask(np.zeros(16000, np.float32)) is None
    noise = np.random.default_rng(0).standard_normal(16000).astype(np.float32)
    assert pp.speech_mask(noise) is None  # stationary noise: no speech found


# ---------------------------------------------------------------------------
# Offsets
# ---------------------------------------------------------------------------


def test_apply_offset_shifts_and_never_overlaps():
    ws = _words([(0.02, 0.3), (0.35, 0.6)])
    out = pp.apply_offset(ws, -40, 100, duration=0.65)
    assert out[0].start == 0.0  # clamped
    assert out[0].end == pytest.approx(0.31)  # capped at the next start
    assert out[1].start == pytest.approx(0.31)
    assert out[1].end == pytest.approx(0.65)  # clamped to the duration


def test_finish_without_repair_only_offsets():
    ws = _words([(1.0, 1.0)])
    out, flagged = pp.finish(ws, duration=2.0, repair=False, offset_ms=10)
    assert out == [W("w0", 1.01, 1.01)] and flagged == []


# ---------------------------------------------------------------------------
# CTC decoding (no model)
# ---------------------------------------------------------------------------


def _emissions(labels, vocab_size, sharp=8.0):
    """Log-probs that put most mass on ``labels[t]`` at frame t."""
    lp = np.full((len(labels), vocab_size), -sharp, np.float32)
    lp[np.arange(len(labels)), labels] = 0.0
    return lp - np.log(np.exp(lp).sum(axis=1, keepdims=True))


def test_viterbi_follows_the_emissions():
    # frames: blank a a blank b blank blank a   targets: a b a   (blank=0)
    lp = _emissions([0, 1, 1, 0, 2, 0, 0, 1], 3)
    path = viterbi_numpy(lp, np.array([1, 2, 1]), 0)
    assert path.tolist() == [-1, 0, 0, -1, 1, -1, -1, 2]
    assert target_spans(path, 3) == [(1, 2), (4, 4), (7, 7)]


def test_viterbi_repeated_targets_need_a_blank():
    lp = _emissions([1, 1, 1, 1], 2)
    path = viterbi_numpy(lp, np.array([1, 1]), 0)
    assert (path == -1).sum() >= 1 and set(path[path >= 0]) == {0, 1}


def test_viterbi_rejects_too_little_audio():
    with pytest.raises(ValueError):
        viterbi_numpy(_emissions([1, 2], 4), np.array([1, 2, 3]), 0)


def test_package_viterbi_agrees_with_numpy():
    pytest.importorskip("ctc_forced_aligner")
    from named_pipes.stt.align.ctc import _viterbi_package

    rng = np.random.default_rng(0)
    lp = np.log(rng.dirichlet(np.ones(12) * 0.3, size=300)).astype(np.float32)
    targets = rng.integers(1, 12, size=40)
    a, b = viterbi_numpy(lp, targets, 0), _viterbi_package(lp, targets, 0)
    assert target_spans(a, 40) == target_spans(b, 40)


class _FakeCTC(CTCAligner):
    """CTCAligner over scripted emissions: letters a-z, '|' delimiter."""

    def __init__(self, frames, **kw):
        super().__init__("fake", offset_ms=0, end_offset_ms=0, **kw)
        letters = "abcdefghijklmnopqrstuvwxyz'"
        self._vocab = {"<pad>": 0, "|": 1, **{c: i + 2 for i, c in enumerate(letters)}}
        self._delim = 1
        self._net = object()  # loaded
        self._frames = frames

    def emissions(self, audio):
        labels = [self._vocab.get(c, 0) if c != "_" else 0 for c in self._frames]
        return _emissions(labels, len(self._vocab))


def test_ctc_aligner_maps_frames_back_to_input_words():
    #        0123456789012345678901234
    frames = "__hi_|___two_|__cats____"
    al = _FakeCTC(frames, repair=False)
    audio = np.zeros(len(frames) * 320, np.float32)
    out = al.align(audio, "Hi, 2 cats!")
    assert [w.word for w in out] == ["Hi,", "2", "cats!"]
    assert out[0].start == pytest.approx(2 * 0.02)
    assert out[0].end == pytest.approx(4 * 0.02)
    assert out[1].start == pytest.approx(9 * 0.02)
    assert out[2].end == pytest.approx(20 * 0.02)


@pytest.mark.parametrize("star", ["edges", "segment"])
def test_ctc_aligner_star_tokens_are_not_words(star):
    frames = "__um_uh__hi__|_yes___"
    al = _FakeCTC(frames, star=star, repair=False)
    out = al.align(np.zeros(len(frames) * 320, np.float32), "hi yes")
    assert [w.word for w in out] == ["hi", "yes"]
    assert out[0].start == pytest.approx(9 * 0.02)
    assert out[1].start == pytest.approx(15 * 0.02)


def test_ctc_aligner_spreads_words_when_audio_is_too_short():
    al = _FakeCTC("__a__", repair=False)
    out = al.align(np.zeros(5 * 320, np.float32), "many words here")
    assert [w.word for w in out] == ["many", "words", "here"]
    assert al.last_repaired == [0, 1, 2]


def test_ctc_aligner_rejects_unknown_star_mode():
    with pytest.raises(ValueError):
        CTCAligner(star="sometimes")
