"""
© 2025–2026, Stefan Webb. Some Rights Reserved.

Except where otherwise noted, this work is licensed under a
Creative Commons Attribution-ShareAlike 4.0 International License
https://creativecommons.org/licenses/by-sa/4.0/deed.en

The files an stt-batch job writes.

The JSON document (:func:`build_document`) holds everything; every other
format is rendered from that document alone, so an edited JSON file can be
rendered again without the audio or the model.
"""

import json
import uuid

from named_pipes.stt.align.batch import cues, subtitles
from named_pipes.stt.pipeline.base import WordTiming

__all__ = [
    "LONG_PAUSE_S",
    "OUTPUTS",
    "PREMIERE_LANGUAGES",
    "build_document",
    "file_name",
    "premiere_language",
    "render",
    "to_json",
    "to_premiere",
    "to_srt",
    "to_txt",
    "to_vtt",
]

#: The files a job can write; ``json`` is always written.
OUTPUTS = ("json", "premiere", "srt", "vtt", "txt")
#: Without speakers, a pause this long (seconds) starts a new paragraph in txt.
LONG_PAUSE_S = 2.0

_SUFFIXES = {
    "json": ".json",
    "premiere": ".premiere.json",
    "srt": ".srt",
    "vtt": ".vtt",
    "txt": ".txt",
}


def file_name(stem: str, output: str) -> str:
    """The name of the *output* file for an input named *stem*."""
    return stem + _SUFFIXES[output]


def build_document(
    *,
    source: str,
    duration_s: float,
    backend: str,
    model: str | None,
    language: str | None,
    speakers: list[dict],
    segments: list[dict],
    failed: list[dict],
) -> dict:
    """The JSON document of a transcript.

    *speakers* are ``{id, name}``; *segments* are ``{id, start, end, text,
    language, speaker, words: [{word, start, end, confidence}]}``; *failed*
    are ``{start, end, message}``.
    """
    return {
        "format": "named-pipes/stt-batch",
        "version": 1,
        "source": source,
        "duration_s": duration_s,
        "backend": backend,
        "model": model,
        "language": language,
        "speakers": speakers,
        "segments": segments,
        "failed": failed,
    }


def to_json(doc: dict) -> str:
    return json.dumps(doc, ensure_ascii=False, indent=2) + "\n"


def render(doc: dict, output: str) -> str:
    """The contents of the *output* file (one of :data:`OUTPUTS`) for *doc*."""
    if output == "premiere":
        return json.dumps(to_premiere(doc), ensure_ascii=False, indent=2)
    return _RENDERERS[output](doc)


# ---------------------------------------------------------------------------
# Adobe Premiere Pro static transcript
# ---------------------------------------------------------------------------

#: The languages Premiere accepts, besides ``??-??`` for unknown.
PREMIERE_LANGUAGES = (
    "en-us",
    "en-gb",
    "zh-hk",
    "cmn-hans",
    "cmn-hant",
    "es-es",
    "de-de",
    "fr-fr",
    "ja-jp",
    "pt-pt",
    "pt-br",
    "ko-kr",
    "it-it",
    "ru-ru",
    "hi-in",
    "nb-no",
    "sv-se",
    "nl-nl",
    "da-dk",
    "id-id",
    "th-th",
    "vi-vn",
    "ms-my",
    "tr-tr",
    "pl-pl",
    "fil-ph",
    "te-in",
    "ml-in",
    "pa-in",
)
PREMIERE_UNKNOWN = "??-??"
#: A code that Premiere's list lacks, mapped to the entry it means.
_PREMIERE_ALIASES = {
    "en": "en-us",
    "es": "es-es",
    "de": "de-de",
    "fr": "fr-fr",
    "ja": "ja-jp",
    "pt": "pt-br",
    "ko": "ko-kr",
    "it": "it-it",
    "ru": "ru-ru",
    "hi": "hi-in",
    "nb": "nb-no",
    "no": "nb-no",
    "sv": "sv-se",
    "nl": "nl-nl",
    "da": "da-dk",
    "id": "id-id",
    "th": "th-th",
    "vi": "vi-vn",
    "ms": "ms-my",
    "tr": "tr-tr",
    "pl": "pl-pl",
    "fil": "fil-ph",
    "te": "te-in",
    "ml": "ml-in",
    "pa": "pa-in",
    "zh": "cmn-hans",
    "cmn": "cmn-hans",
    "zh-hans": "cmn-hans",
    "zh-hant": "cmn-hant",
}
#: Closing quotes and brackets that may follow a sentence's last punctuation.
_CLOSERS = "\"'”’»)]}"


def premiere_language(code: str | None) -> str:
    """*code* as Premiere names it; ``??-??`` for unknown or unlisted."""
    if not code:
        return PREMIERE_UNKNOWN
    code = code.lower()
    if code in PREMIERE_LANGUAGES:
        return code
    return _PREMIERE_ALIASES.get(code, PREMIERE_UNKNOWN)


def _ends_sentence(text: str) -> bool:
    return text.rstrip(_CLOSERS).endswith((".", "?", "!", "…"))


def to_premiere(doc: dict) -> dict:
    """The document as Premiere's static transcript.

    Every speaker gets a new version 4 UUID; without speakers, every segment
    belongs to one ``Speaker 1``.
    """
    language = premiere_language(doc.get("language"))
    named = doc.get("speakers") or [{"id": None, "name": "Speaker 1"}]
    ids = {s["id"]: str(uuid.uuid4()) for s in named}
    speakers = [{"id": ids[s["id"]], "name": s["name"]} for s in named]
    first = speakers[0]["id"]
    segments = []
    for seg in doc["segments"]:
        words = [
            {
                "start": max(0.0, w["start"]),
                "duration": max(0.0, w["end"] - w["start"]),
                "text": w["word"],
                "confidence": (
                    1.0
                    if w.get("confidence") is None
                    else min(1.0, max(0.0, float(w["confidence"])))
                ),
                "eos": _ends_sentence(w["word"]),
                "tags": [],
                "type": "word",
            }
            for w in seg["words"]
        ]
        segments.append(
            {
                "start": max(0.0, seg["start"]),
                "duration": max(0.0, seg["end"] - seg["start"]),
                "language": (
                    premiere_language(seg["language"])
                    if seg.get("language")
                    else language
                ),
                "speaker": ids.get(seg.get("speaker"), first),
                "words": words,
            }
        )
    return {"language": language, "segments": segments, "speakers": speakers}


# ---------------------------------------------------------------------------
# Captions
# ---------------------------------------------------------------------------


def _cues(doc: dict) -> list[tuple[float, float, str]]:
    """Caption cues of every word, breaking where the speaker changes."""
    words: list[WordTiming] = []
    speakers: list[str | None] = []
    for seg in doc["segments"]:
        for w in seg["words"]:
            words.append(WordTiming(w["word"], w["start"], w["end"]))
            speakers.append(seg.get("speaker"))
    return cues(words, speakers=speakers)


def to_srt(doc: dict) -> str:
    return subtitles(_cues(doc), "srt")


def to_vtt(doc: dict) -> str:
    return subtitles(_cues(doc), "vtt")


# ---------------------------------------------------------------------------
# Plain text
# ---------------------------------------------------------------------------


def _clock(t: float) -> str:
    s = int(max(0.0, t))
    return f"[{s // 3600}:{s // 60 % 60:02d}:{s % 60:02d}]"


def to_txt(doc: dict) -> str:
    """Paragraphs headed by their start time (and speaker, with speakers).

    With speakers, a paragraph is a run of segments by one speaker; without,
    a pause of ``LONG_PAUSE_S`` or more starts a new one.
    """
    names = {s["id"]: s["name"] for s in doc.get("speakers") or []}
    paragraphs: list[tuple[str, list[str]]] = []
    previous: dict | None = None
    for seg in doc["segments"]:
        if names:
            new = previous is None or seg.get("speaker") != previous.get("speaker")
        else:
            new = previous is None or seg["start"] - previous["end"] >= LONG_PAUSE_S
        if new:
            head = _clock(seg["start"]) + " "
            name = names.get(seg.get("speaker"))
            if name:
                head += f"{name}: "
            paragraphs.append((head, []))
        paragraphs[-1][1].append(seg["text"])
        previous = seg
    if not paragraphs:
        return ""
    return "\n\n".join(head + " ".join(texts) for head, texts in paragraphs) + "\n"


_RENDERERS = {"json": to_json, "srt": to_srt, "vtt": to_vtt, "txt": to_txt}
