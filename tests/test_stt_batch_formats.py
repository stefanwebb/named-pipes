"""
© 2025–2026, Stefan Webb. Some Rights Reserved.

Except where otherwise noted, this work is licensed under a
Creative Commons Attribution-ShareAlike 4.0 International License
https://creativecommons.org/licenses/by-sa/4.0/deed.en

Tests for the files an stt-batch job writes: the Premiere static transcript
against every rule of Adobe's schema, the captions and the plain text. Each
renderer takes only the JSON document.
"""

import json
import uuid

import pytest

from named_pipes.stt.align.batch import cues
from named_pipes.stt.pipeline.base import WordTiming
from named_pipes.stt_batch.formats import (
    PREMIERE_LANGUAGES,
    build_document,
    file_name,
    premiere_language,
    to_json,
    to_premiere,
    to_srt,
    to_txt,
    to_vtt,
)

ALLOWED = {*PREMIERE_LANGUAGES, "??-??"}


def _seg(i, start, end, text, speaker=None, confidence=0.9, language=None):
    parts = text.split()
    step = (end - start) / len(parts)
    return {
        "id": i,
        "start": start,
        "end": end,
        "text": text,
        "language": language,
        "speaker": speaker,
        "words": [
            {
                "word": w,
                "start": start + k * step,
                "end": start + (k + 1) * step,
                "confidence": confidence,
            }
            for k, w in enumerate(parts)
        ],
    }


def _doc(segments, speakers=(), language="en"):
    return build_document(
        source="/abs/talk.wav",
        duration_s=10.0,
        backend="stub",
        model=None,
        language=language,
        speakers=list(speakers),
        segments=list(segments),
        failed=[],
    )


SPEAKERS = [{"id": "S1", "name": "Speaker 1"}, {"id": "S2", "name": "Speaker 2"}]
DIARIZED = _doc(
    [
        _seg(0, 0.0, 1.0, "Hello there.", "S1"),
        _seg(1, 1.2, 2.0, "Hi!", "S2", confidence=None),
        _seg(2, 2.5, 4.0, "How are “you?”", "S1", confidence=1.4),
    ],
    SPEAKERS,
)
UNDIARIZED = _doc(
    [
        _seg(0, 0.0, 1.0, "Hello there.", confidence=None),
        _seg(1, 4.0, 5.0, "Still here", confidence=-0.2),
    ]
)


def check_premiere(doc: dict) -> dict:
    """Check every rule of Premiere's schema; the transcript."""
    p = to_premiere(doc)
    assert set(p) == {"language", "segments", "speakers"}
    assert p["language"] in ALLOWED
    assert p["speakers"]
    ids = set()
    for speaker in p["speakers"]:
        assert set(speaker) == {"id", "name"}
        assert uuid.UUID(speaker["id"]).version == 4
        assert speaker["name"]
        ids.add(speaker["id"])
    assert p["segments"]
    for seg in p["segments"]:
        assert set(seg) == {"start", "duration", "language", "speaker", "words"}
        assert seg["start"] >= 0 and seg["duration"] >= 0
        assert seg["language"] in ALLOWED
        assert seg["speaker"] in ids
        assert seg["words"]
        for word in seg["words"]:
            assert set(word) == {
                "start",
                "duration",
                "text",
                "confidence",
                "eos",
                "tags",
                "type",
            }
            assert word["start"] >= 0 and word["duration"] >= 0
            assert 0 <= word["confidence"] <= 1
            assert isinstance(word["eos"], bool)
            assert word["tags"] == []
            assert word["type"] == "word"
            assert word["text"]
    json.dumps(p)  # serialisable
    return p


def test_premiere_with_speakers():
    p = check_premiere(DIARIZED)
    assert [s["name"] for s in p["speakers"]] == ["Speaker 1", "Speaker 2"]
    s1, s2 = (s["id"] for s in p["speakers"])
    assert [seg["speaker"] for seg in p["segments"]] == [s1, s2, s1]
    assert p["language"] == "en-us"
    words = [w for seg in p["segments"] for w in seg["words"]]
    assert [w["eos"] for w in words] == [False, True, True, False, False, True]
    assert words[2]["confidence"] == 1.0  # null
    assert words[3]["confidence"] == 1.0  # clamped from 1.4


def test_premiere_without_speakers_has_one_speaker_1():
    p = check_premiere(UNDIARIZED)
    assert len(p["speakers"]) == 1
    assert p["speakers"][0]["name"] == "Speaker 1"
    assert {seg["speaker"] for seg in p["segments"]} == {p["speakers"][0]["id"]}
    confidences = [w["confidence"] for seg in p["segments"] for w in seg["words"]]
    assert confidences == [1.0, 1.0, 0.0, 0.0]


def test_null_confidence_stays_null_in_the_json_file():
    saved = json.loads(to_json(UNDIARIZED))
    assert saved["segments"][0]["words"][0]["confidence"] is None
    assert saved["format"] == "named-pipes/stt-batch"
    assert saved["version"] == 1
    check_premiere(saved)


@pytest.mark.parametrize(
    ("code", "expected"),
    [
        ("en", "en-us"),
        ("EN", "en-us"),
        ("ja-JP", "ja-jp"),
        ("ja", "ja-jp"),
        ("pt", "pt-br"),
        ("pt-PT", "pt-pt"),
        ("en-GB", "en-gb"),
        ("zh", "cmn-hans"),
        ("zh-Hant", "cmn-hant"),
        ("no", "nb-no"),
        ("en-AU", "??-??"),
        ("xx", "??-??"),
        (None, "??-??"),
        ("", "??-??"),
    ],
)
def test_premiere_language(code, expected):
    assert premiere_language(code) == expected


@pytest.mark.parametrize("language", ["ja-jp", "xx", None])
def test_premiere_language_of_the_document_and_its_segments(language):
    doc = _doc([_seg(0, 0.0, 1.0, "Hi."), _seg(1, 1, 2, "Hola.", language="es")])
    doc["language"] = language
    p = check_premiere(doc)
    expected = premiere_language(language)
    assert p["language"] == expected
    assert [seg["language"] for seg in p["segments"]] == [expected, "es-es"]


def test_file_names():
    assert [
        file_name("talk", o) for o in ("json", "premiere", "srt", "vtt", "txt")
    ] == [
        "talk.json",
        "talk.premiere.json",
        "talk.srt",
        "talk.vtt",
        "talk.txt",
    ]


# ---------------------------------------------------------------------------
# Captions
# ---------------------------------------------------------------------------


def test_captions_break_on_speaker_change():
    words = [WordTiming("Yes", 0.0, 0.3), WordTiming("no", 0.4, 0.6)]
    assert len(cues(words)) == 1
    assert cues(words, speakers=["S1", "S2"]) == [
        (0.0, 0.3, "Yes"),
        (0.4, 0.6, "no"),
    ]
    assert len(cues(words, speakers=["S1", "S1"])) == 1
    with pytest.raises(ValueError):
        cues(words, speakers=["S1"])

    doc = _doc(
        [_seg(0, 0.0, 0.3, "Yes", "S1"), _seg(1, 0.4, 0.6, "no", "S2")], SPEAKERS
    )
    assert to_srt(doc) == (
        "1\n00:00:00,000 --> 00:00:00,300\nYes\n\n"
        "2\n00:00:00,400 --> 00:00:00,600\nno\n"
    )
    doc["speakers"] = []
    for seg in doc["segments"]:
        seg["speaker"] = None
    assert to_srt(doc) == "1\n00:00:00,000 --> 00:00:00,600\nYes no\n"


def test_vtt_has_a_header_and_dots_and_no_speaker_names():
    vtt = to_vtt(DIARIZED)
    assert vtt.startswith("WEBVTT\n\n00:00:00.000 --> ")
    assert "Speaker" not in vtt and "<" not in vtt
    assert "," not in vtt.split("\n")[2]


# ---------------------------------------------------------------------------
# Plain text
# ---------------------------------------------------------------------------


def test_txt_with_speakers_joins_turns_into_paragraphs():
    doc = _doc(
        [
            _seg(0, 0.0, 1.0, "Hello there.", "S1"),
            _seg(1, 1.1, 2.0, "Welcome.", "S1"),
            _seg(2, 3725.0, 3726.0, "Thanks.", "S2"),
        ],
        SPEAKERS,
    )
    assert to_txt(doc) == (
        "[0:00:00] Speaker 1: Hello there. Welcome.\n\n[1:02:05] Speaker 2: Thanks.\n"
    )


def test_txt_without_speakers_breaks_at_long_pauses():
    doc = _doc(
        [
            _seg(0, 0.0, 1.0, "One."),
            _seg(1, 2.9, 3.5, "Two."),
            _seg(2, 5.5, 6.0, "Three."),
        ]
    )
    assert to_txt(doc) == "[0:00:00] One. Two.\n\n[0:00:05] Three.\n"
