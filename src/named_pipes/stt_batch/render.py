"""
© 2025–2026, Stefan Webb. Some Rights Reserved.

Except where otherwise noted, this work is licensed under a
Creative Commons Attribution-ShareAlike 4.0 International License
https://creativecommons.org/licenses/by-sa/4.0/deed.en

Rendering an edited transcript again: what the ``render`` command does.

:func:`load_transcript` reads and checks a JSON transcript this server wrote.
:func:`reconcile` rebuilds the words of each segment whose ``text`` was
edited, keeping the times of the words that are still there;
:func:`apply_speaker_names` renames speakers. :func:`render_files` renders
the files in memory, and :func:`write_atomic` writes each one through a
temporary file, so a file is either written whole or not at all.
"""

import copy
import difflib
import itertools
import json
import os
import tempfile

from named_pipes.stt.align.batch import _norm
from named_pipes.stt_batch import formats

__all__ = [
    "RenderError",
    "apply_speaker_names",
    "load_transcript",
    "rebuild_words",
    "reconcile",
    "render_files",
    "renderable",
    "write_atomic",
]

FORMAT = "named-pipes/stt-batch"
VERSION = 1

#: The keys :func:`formats.build_document` writes: every transcript has them.
_KEYS = (
    "format",
    "version",
    "source",
    "duration_s",
    "backend",
    "model",
    "language",
    "speakers",
    "segments",
    "failed",
)


class RenderError(Exception):
    """The request cannot be served; the message, as it is, says why."""


# ---------------------------------------------------------------------------
# Reading the transcript
# ---------------------------------------------------------------------------


def load_transcript(path: str) -> dict:
    """The transcript at *path*, checked; :class:`RenderError` if it is not one."""
    if not os.path.isfile(path) or not os.access(path, os.R_OK):
        raise RenderError(f"no readable transcript file at '{path}'")
    try:
        with open(path, "rb") as f:
            raw = f.read()
    except OSError:
        raise RenderError(f"no readable transcript file at '{path}'") from None
    try:
        doc = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise RenderError(f"'{path}' is not valid JSON: {exc}") from None
    if not isinstance(doc, dict) or doc.get("format") != FORMAT:
        raise RenderError(
            f'\'{path}\' is not an stt-batch transcript (no "format": "{FORMAT}")'
        )
    version = doc.get("version")
    if type(version) is not int or version != VERSION:
        raise RenderError(
            f"'{path}' has transcript version {json.dumps(version)}; "
            f"this server reads version {VERSION}"
        )
    problem = _shape_problem(doc)
    if problem is not None:
        raise RenderError(f"'{path}' is not a valid transcript: {problem}")
    return doc


def _number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _shape_problem(doc: dict) -> str | None:
    """The first field of *doc* with the wrong shape, as ``<field> must be …``."""
    for key in _KEYS:
        if key not in doc:
            return f"{key} is missing"
    speakers = doc["speakers"]
    if not isinstance(speakers, list):
        return "speakers must be a list"
    ids: set[str] = set()
    for i, speaker in enumerate(speakers):
        where = f"speakers[{i}]"
        if not isinstance(speaker, dict):
            return f"{where} must be an object"
        if not isinstance(speaker.get("id"), str):
            return f"{where}.id must be a string"
        if not isinstance(speaker.get("name"), str):
            return f"{where}.name must be a string"
        if speaker["id"] in ids:
            return f"{where}.id '{speaker['id']}' is not unique"
        ids.add(speaker["id"])
    segments = doc["segments"]
    if not isinstance(segments, list):
        return "segments must be a list"
    for i, seg in enumerate(segments):
        where = f"segments[{i}]"
        if not isinstance(seg, dict):
            return f"{where} must be an object"
        for key in ("start", "end"):
            if not _number(seg.get(key)):
                return f"{where}.{key} must be a number"
        if not isinstance(seg.get("text"), str):
            return f"{where}.text must be a string"
        if "language" not in seg or not (
            seg["language"] is None or isinstance(seg["language"], str)
        ):
            return f"{where}.language must be a string or null"
        if "speaker" not in seg or not (
            seg["speaker"] is None or seg["speaker"] in ids
        ):
            return f"{where}.speaker must be null or one of the speakers' ids"
        words = seg.get("words")
        if not isinstance(words, list):
            return f"{where}.words must be a list"
        for j, w in enumerate(words):
            at = f"{where}.words[{j}]"
            if not isinstance(w, dict):
                return f"{at} must be an object"
            if not isinstance(w.get("word"), str):
                return f"{at}.word must be a string"
            for key in ("start", "end"):
                if not _number(w.get(key)):
                    return f"{at}.{key} must be a number"
            if "confidence" not in w or not (
                w["confidence"] is None or _number(w["confidence"])
            ):
                return f"{at}.confidence must be a number or null"
    if not isinstance(doc["failed"], list):
        return "failed must be a list"
    return None


# ---------------------------------------------------------------------------
# Words from edited text
# ---------------------------------------------------------------------------


def _spread(tokens: list[str], start: float, end: float) -> list[dict]:
    """*tokens* sharing ``[start, end]`` evenly, with no confidence."""
    step = (end - start) / len(tokens)
    return [
        {
            "word": token,
            "start": start + k * step,
            "end": start + (k + 1) * step,
            "confidence": None,
        }
        for k, token in enumerate(tokens)
    ]


def rebuild_words(segment: dict) -> list[dict]:
    """The words of *segment*'s ``text``, timed from its existing words.

    When the words already spell the text, the segment's own ``words`` list
    is returned. Otherwise matched words keep their times and confidence,
    replaced words share the span of the words they replace, inserted words
    fill the gap between their neighbours and removed words are dropped;
    then no word starts before the one before it, or ends before it starts.
    """
    words = segment["words"]
    tokens = segment["text"].split()
    old = [w["word"].strip() for w in words]
    if tokens == old:
        return words
    matcher = difflib.SequenceMatcher(
        None, [_norm(t) for t in tokens], [_norm(w) for w in old], autojunk=False
    )
    out: list[dict] = []
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            for k in range(i2 - i1):
                w = words[j1 + k]
                out.append(
                    {
                        "word": tokens[i1 + k],
                        "start": w["start"],
                        "end": w["end"],
                        "confidence": w["confidence"],
                    }
                )
        elif tag == "replace":
            out += _spread(tokens[i1:i2], words[j1]["start"], words[j2 - 1]["end"])
        elif i2 > i1:
            # Tokens with no old words (difflib's "delete", as the text is
            # the first sequence): they fill the gap. Old words with no
            # tokens (its "insert") are dropped.
            start = out[-1]["end"] if out else segment["start"]
            end = words[j1]["start"] if j1 < len(words) else segment["end"]
            out += _spread(tokens[i1:i2], start, max(start, end))
    for prev, w in itertools.pairwise(out):
        w["start"] = max(w["start"], prev["start"])
    for w in out:
        w["end"] = max(w["end"], w["start"])
    return out


def reconcile(doc: dict) -> tuple[dict, bool]:
    """A copy of *doc* with every segment's words rebuilt; and whether any changed."""
    doc = copy.deepcopy(doc)
    changed = False
    for seg in doc["segments"]:
        words = rebuild_words(seg)
        if words is not seg["words"]:
            seg["words"] = words
            changed = True
    return doc, changed


def renderable(doc: dict) -> dict:
    """*doc* without the segments that have no words."""
    return {**doc, "segments": [seg for seg in doc["segments"] if seg["words"]]}


# ---------------------------------------------------------------------------
# Speaker names
# ---------------------------------------------------------------------------


def apply_speaker_names(doc: dict, names) -> bool:
    """Rename *doc*'s speakers from *names* (``{id: name}``); whether one changed."""
    if not isinstance(names, dict) or not all(
        isinstance(k, str) and isinstance(v, str) and v.strip()
        for k, v in names.items()
    ):
        raise RenderError("'speaker_names' must map speaker ids to non-empty names")
    by_id = {s["id"]: s for s in doc["speakers"]}
    unknown = [k for k in names if k not in by_id]
    if unknown:
        valid = ", ".join(by_id) or "none (this transcript has no speakers)"
        raise RenderError(f"unknown speaker ids {unknown}; valid: {valid}")
    changed = False
    for speaker_id, name in names.items():
        name = name.strip()
        if by_id[speaker_id]["name"] != name:
            by_id[speaker_id]["name"] = name
            changed = True
    return changed


# ---------------------------------------------------------------------------
# Writing
# ---------------------------------------------------------------------------


def render_files(doc: dict, outputs: list[str]) -> dict[str, str]:
    """The contents of each of *outputs*, by name.

    ``json`` holds every segment; the other files leave out segments without
    words.
    """
    shown = renderable(doc)
    return {
        name: formats.render(doc if name == "json" else shown, name) for name in outputs
    }


def _umask() -> int:
    """The process's umask; read (by setting it and back) once, at import."""
    mask = os.umask(0o022)
    os.umask(mask)
    return mask


#: The mode of a file written here, as ``open`` would make it.
_FILE_MODE = 0o666 & ~_umask()


def write_atomic(path: str, text: str, *, replace: bool) -> None:
    """Write *text* to *path* through a temporary file in the same folder.

    With *replace*, whatever is at *path* (a symlink included) is replaced;
    without, :class:`RenderError` if anything is there, even if it appeared
    since the caller looked. The temporary file never remains.
    """
    folder, base = os.path.split(path)
    fd, tmp = tempfile.mkstemp(dir=folder, prefix="." + base + ".", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            os.fchmod(f.fileno(), _FILE_MODE)
            f.write(text)
            f.flush()
        if replace:
            os.replace(tmp, path)
        else:
            try:
                os.link(tmp, path)
            except FileExistsError:
                raise RenderError(f"the output file '{path}' already exists") from None
    finally:
        try:
            os.remove(tmp)
        except FileNotFoundError:
            pass
