"""Unit tests for the TTS chunker and text normaliser (CI-runnable, no models)."""

import pytest

from named_pipes.tts.chunker import TextChunker
from named_pipes.tts.normalize import (
    normalize_for_speech,
    number_to_words,
    ordinal_to_words,
    year_to_words,
)


def feed_tokens(chunker, text):
    out = []
    for tok in text.split(" "):
        out += chunker.feed(tok + " ")
    return out


# --- chunker ---------------------------------------------------------------


def test_first_clause_is_released_early():
    c = TextChunker(first_min_words=6)
    out = feed_tokens(
        c, "Well, the weather today is lovely, and tomorrow looks fine too."
    )
    assert out[0] == "Well, the weather today is lovely,"
    assert out[1] == "and tomorrow looks fine too."


def test_short_first_clause_waits_for_more_words():
    c = TextChunker(first_min_words=6)
    assert c.feed("Hi, ") == []
    assert c.feed("there. ") == ["Hi, there."]


def test_later_chunks_are_whole_sentences():
    c = TextChunker(first_min_words=3)
    out = feed_tokens(c, "One two three four, five six. Seven, eight, nine. Ten")
    assert out == ["One two three four,", "five six.", "Seven, eight, nine."]
    assert c.flush() == ["Ten"]


def test_first_clause_policy_can_be_disabled():
    c = TextChunker(first_min_words=0)
    out = feed_tokens(c, "Alpha beta gamma delta epsilon zeta, eta theta. Iota")
    assert out == ["Alpha beta gamma delta epsilon zeta, eta theta."]


def test_abbreviations_and_decimals_do_not_split():
    c = TextChunker(first_min_words=0)
    out = feed_tokens(c, "Dr. Smith paid 3.14 dollars, e.g. a lot. Next one")
    assert out == ["Dr. Smith paid 3.14 dollars, e.g. a lot."]


def test_newline_ends_a_chunk():
    c = TextChunker(first_min_words=0)
    assert c.feed("A heading\nThen text") == ["A heading"]
    assert c.flush() == ["Then text"]


def test_long_run_without_boundary_is_split():
    c = TextChunker(first_min_words=0, max_chars=40)
    out = c.feed("word " * 30)
    assert out and all(len(chunk) <= 40 for chunk in out)


def test_flush_starts_new_utterance_and_reset_clears():
    c = TextChunker(first_min_words=2)
    c.feed("one two, three")
    c.reset()
    assert c.pending == ""
    assert c.feed("four five, six ") == ["four five,"]


def test_take_pending_keeps_utterance_open():
    c = TextChunker(first_min_words=6)
    c.feed("Thinking about it")
    assert c.take_pending() == "Thinking about it"
    # No longer the first chunk: a short clause no longer splits early.
    assert c.feed(" more, words. ") == ["more, words."]


# --- normaliser ------------------------------------------------------------


@pytest.mark.parametrize(
    "n, words",
    [
        (0, "zero"),
        (7, "seven"),
        (42, "forty-two"),
        (100, "one hundred"),
        (1234, "one thousand two hundred thirty-four"),
        (2_000_001, "two million one"),
    ],
)
def test_number_to_words(n, words):
    assert number_to_words(n) == words


def test_years_and_ordinals():
    assert year_to_words(1999) == "nineteen ninety-nine"
    assert year_to_words(2026) == "twenty twenty-six"
    assert year_to_words(2005) == "two thousand five"
    assert year_to_words(1905) == "nineteen oh five"
    assert ordinal_to_words(1) == "first"
    assert ordinal_to_words(22) == "twenty-second"
    assert ordinal_to_words(40) == "fortieth"


def test_markdown_and_urls_are_stripped():
    text = "## Title\n- **Bold** and `code` see [docs](https://x.io/a) or https://www.example.com/p?q=1 🎉"
    out = normalize_for_speech(text, expand_numbers=False)
    assert "#" not in out and "*" not in out and "`" not in out
    assert "docs" in out and "example.com" in out
    assert "https" not in out and "🎉" not in out


def test_numbers_money_percent_expanded_for_english():
    out = normalize_for_speech("It cost $3.50, up 12% on the 1st of May 2026; 3.5 kg.")
    assert "three dollars and fifty cents" in out
    assert "twelve percent" in out
    assert "first" in out
    assert "twenty twenty-six" in out
    assert "three point five" in out


def test_identifiers_left_alone():
    out = normalize_for_speech("Call 5551234567 about v2 and GPT4.")
    assert "v2" in out and "GPT4" in out
    assert "five five five" in out


def test_no_number_expansion_when_disabled():
    assert normalize_for_speech("42 apples", expand_numbers=False) == "42 apples"
