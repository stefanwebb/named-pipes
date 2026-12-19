"""
© 2025–2026, Stefan Webb. Some Rights Reserved.

Except where otherwise noted, this work is licensed under a
Creative Commons Attribution-ShareAlike 4.0 International License
https://creativecommons.org/licenses/by-sa/4.0/deed.en

Tests for the stt-batch ``render`` command: rendering a transcript again
gives the job's files, edited text gets its words rebuilt, speakers are
renamed, bad requests are refused without writing anything, and ``render``
answers while a job runs and after the model failed to load. Real FIFOs,
stub backend, WAV files written with soundfile (no ffmpeg needed).
"""

import itertools
import json
import os
import threading

import numpy as np
import pytest

from named_pipes.stt_batch import STTBatchConfig, STTBatchServer, formats, render
from named_pipes.stt_batch.backends import STUB_SEGMENTS
from named_pipes.tools.client import ToolClient

sf = pytest.importorskip("soundfile")

_names = itertools.count()


@pytest.fixture(autouse=True)
def no_ffmpeg(monkeypatch):
    """Read WAV files with soundfile, so these tests never need ffmpeg."""
    monkeypatch.setattr("named_pipes.stt_batch.decode.find_ffmpeg", lambda: None)


@pytest.fixture
def talk(tmp_path):
    """A 7 s WAV file of quiet noise at 16 kHz."""
    path = tmp_path / "talk.wav"
    rng = np.random.default_rng(0)
    sf.write(path, (rng.standard_normal(7 * 16000) * 0.01).astype(np.float32), 16000)
    return str(path)


@pytest.fixture
def stt_batch(tmp_path, monkeypatch):
    """``stt_batch(**backend_kwargs)``: a listening server with the stub backend."""
    pipes = tmp_path / "pipes"
    pipes.mkdir()
    monkeypatch.setenv("NAMED_PIPES_DIR", str(pipes))
    servers: list[STTBatchServer] = []

    def make(**backend_kwargs):
        config = STTBatchConfig(
            name=f"t{os.getpid()}sttr{next(_names)}",
            backend="stub",
            backend_kwargs=backend_kwargs,
            verbose=False,
        )
        server = STTBatchServer(config)
        servers.append(server)
        server.listen()
        assert server.wait_until_ready(5)
        return server

    yield make
    for server in servers:
        server.close()


class Events:
    """Every event a client receives, but state changes."""

    def __init__(self, client: ToolClient):
        self.items: list[dict] = []
        self._cond = threading.Condition()
        client.on_any(self._on_event)

    def _on_event(self, msg: dict) -> None:
        if msg["event"] == "state_changed":
            return
        with self._cond:
            self.items.append(msg)
            self._cond.notify_all()

    def wait_for(self, event: str, job_id: str, timeout: float = 5) -> dict:
        def found():
            return next(
                (
                    m
                    for m in self.items
                    if m["event"] == event and m.get("job_id") == job_id
                ),
                None,
            )

        with self._cond:
            assert self._cond.wait_for(found, timeout), f"no {event} for {job_id}"
            return found()

    def seen(self, event: str, job_id: str) -> bool:
        with self._cond:
            return any(
                m["event"] == event and m.get("job_id") == job_id for m in self.items
            )


def _job(server, **fields) -> dict:
    """Run one transcribe job to its end: its job_done."""
    with ToolClient(server.name) as client:
        events = Events(client)
        queued = client.request("transcribe", **fields)
        assert queued["event"] == "job_queued", queued
        return events.wait_for("job_done", queued["job_id"])


def _render(server, **fields) -> dict:
    with ToolClient(server.name) as client:
        reply = client.request("render", **fields)
    assert reply is not None
    return reply


def _read(path) -> str:
    with open(path, encoding="utf-8") as f:
        return f.read()


def _read_bytes(path) -> bytes:
    with open(path, "rb") as f:
        return f.read()


def _write_json(path, doc) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(doc, f, indent=2)


def _snapshot(folder) -> dict[str, bytes]:
    """Every file in *folder* and its contents."""
    return {
        name: _read_bytes(os.path.join(folder, name)) for name in os.listdir(folder)
    }


def _premiere_by_position(path) -> dict:
    """The Premiere file with each speaker UUID replaced by its position."""
    doc = json.loads(_read(path))
    position = {s["id"]: i for i, s in enumerate(doc["speakers"])}
    for s in doc["speakers"]:
        s["id"] = position[s["id"]]
    for seg in doc["segments"]:
        seg["speaker"] = position[seg["speaker"]]
    return doc


def _stub_document(speakers: bool = True) -> dict:
    """The stub's transcript as a job would write it, without running a job."""
    ids = {"A": "S1", "B": "S2"}
    segments = [
        {
            "id": i,
            "start": seg.start,
            "end": seg.end,
            "text": seg.text,
            "language": "en",
            "speaker": ids[str(seg.speaker)] if speakers else None,
            "words": [
                {
                    "word": w.word,
                    "start": w.start,
                    "end": w.end,
                    "confidence": w.confidence,
                }
                for w in seg.words
            ],
        }
        for i, seg in enumerate(STUB_SEGMENTS)
    ]
    return formats.build_document(
        source="/abs/talk.wav",
        duration_s=6.0,
        backend="stub",
        model=None,
        language="en",
        speakers=(
            [{"id": "S1", "name": "Speaker 1"}, {"id": "S2", "name": "Speaker 2"}]
            if speakers
            else []
        ),
        segments=segments,
        failed=[],
    )


def _starts_rise(words: list[dict], key: str = "start") -> bool:
    starts = [w[key] for w in words]
    return starts == sorted(starts)


# ---------------------------------------------------------------------------
# Rendering an unedited transcript gives the job's files
# ---------------------------------------------------------------------------


def test_an_unedited_transcript_renders_the_jobs_files(stt_batch, talk, tmp_path):
    server = stt_batch()
    a, b = tmp_path / "a", tmp_path / "b"
    done = _job(server, path=talk, diarize=True, out_dir=str(a))
    source = done["files"]["json"]
    before = _read_bytes(source)
    reply = _render(
        server,
        transcript=source,
        outputs=["txt", "premiere", "vtt", "srt", "srt"],
        out_dir=str(b),
    )
    assert reply["event"] == "rendered", reply  # matched by its req_id
    assert reply["warnings"] == []
    assert reply["files"] == {
        name: str(b / formats.file_name("talk", name))
        for name in ("premiere", "srt", "vtt", "txt")
    }
    for name in ("srt", "vtt", "txt"):
        assert _read_bytes(reply["files"][name]) == _read_bytes(done["files"][name])
    assert _premiere_by_position(reply["files"]["premiere"]) == _premiere_by_position(
        done["files"]["premiere"]
    )
    assert _read_bytes(source) == before
    assert sorted(os.listdir(b)) == [
        "talk.premiere.json",
        "talk.srt",
        "talk.txt",
        "talk.vtt",
    ]


# ---------------------------------------------------------------------------
# Edited text
# ---------------------------------------------------------------------------


def _edit_first_segment(path, text: str) -> None:
    doc = json.loads(_read(path))
    doc["segments"][0]["text"] = text
    _write_json(path, doc)


def _render_edited(server, talk, tmp_path, text: str) -> tuple[dict, dict, dict]:
    """A's premiere words, B's premiere words, and B's files after editing."""
    a, b = tmp_path / "a", tmp_path / "b"
    done = _job(server, path=talk, out_dir=str(a), outputs=["premiere", "srt"])
    _edit_first_segment(done["files"]["json"], text)
    reply = _render(
        server,
        transcript=done["files"]["json"],
        outputs=["premiere", "srt"],
        out_dir=str(b),
    )
    assert reply["event"] == "rendered", reply
    old = json.loads(_read(done["files"]["premiere"]))
    new = json.loads(_read(reply["files"]["premiere"]))
    return old, new, reply["files"]


def test_a_replaced_word_takes_the_old_words_times(stt_batch, talk, tmp_path):
    old, new, files = _render_edited(stt_batch(), talk, tmp_path, "Hello and goodbye.")
    old_words = old["segments"][0]["words"]
    new_words = new["segments"][0]["words"]
    assert [w["text"] for w in new_words] == ["Hello", "and", "goodbye."]
    for o, n in zip(old_words, new_words, strict=True):
        assert (n["start"], n["duration"]) == (o["start"], o["duration"])
    assert new_words[2]["confidence"] == 1.0  # null: written as 1.0
    for o, n in zip(old["segments"][1:], new["segments"][1:], strict=True):
        assert n["words"] == o["words"]
    srt = _read(files["srt"])
    assert "goodbye." in srt and "welcome" not in srt
    assert _starts_rise(new_words)


def test_an_inserted_word_falls_between_its_neighbours(stt_batch, talk, tmp_path):
    _, new, files = _render_edited(
        stt_batch(), talk, tmp_path, "Hello and very warm welcome."
    )
    words = new["segments"][0]["words"]
    assert [w["text"] for w in words] == ["Hello", "and", "very", "warm", "welcome."]
    for i in (2, 3):
        assert words[1]["start"] <= words[i]["start"] <= words[4]["start"]
    assert _starts_rise(words)
    assert "very warm" in _read(files["srt"])


def test_a_removed_word_is_gone(stt_batch, talk, tmp_path):
    old, new, files = _render_edited(stt_batch(), talk, tmp_path, "Hello welcome.")
    words = new["segments"][0]["words"]
    assert [w["text"] for w in words] == ["Hello", "welcome."]
    old_words = old["segments"][0]["words"]
    assert words == [old_words[0], old_words[2]]
    assert _starts_rise(words)
    assert "Hello welcome." in _read(files["srt"])


def _segment(text: str, *words: tuple[str, float, float]) -> dict:
    return {
        "id": 0,
        "start": 0.0,
        "end": 4.0,
        "text": text,
        "language": "en",
        "speaker": None,
        "words": [
            {"word": w, "start": s, "end": e, "confidence": 0.5} for w, s, e in words
        ],
    }


ABC = (("a", 0.5, 1.0), ("b", 1.5, 2.0), ("c", 2.5, 3.0))


def _times(words: list[dict]) -> list[tuple[str, float, float, float | None]]:
    return [
        (w["word"], round(w["start"], 6), round(w["end"], 6), w["confidence"])
        for w in words
    ]


def test_rebuild_words_returns_the_words_when_they_agree():
    seg = _segment("a  b c", *ABC)
    assert render.rebuild_words(seg) is seg["words"]


def test_rebuild_words_equal_keeps_times_and_takes_the_texts_spelling():
    seg = _segment("A, b C", *ABC)
    assert _times(render.rebuild_words(seg)) == [
        ("A,", 0.5, 1.0, 0.5),
        ("b", 1.5, 2.0, 0.5),
        ("C", 2.5, 3.0, 0.5),
    ]


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        # replace 1:1
        ("a x c", [("a", 0.5, 1.0, 0.5), ("x", 1.5, 2.0, None), ("c", 2.5, 3.0, 0.5)]),
        # replace 1 word by 2 tokens: they share its span
        (
            "a x y c",
            [
                ("a", 0.5, 1.0, 0.5),
                ("x", 1.5, 1.75, None),
                ("y", 1.75, 2.0, None),
                ("c", 2.5, 3.0, 0.5),
            ],
        ),
        # replace 2 words by 1 token: it takes both spans
        ("a x", [("a", 0.5, 1.0, 0.5), ("x", 1.5, 3.0, None)]),
        # insert at the start: from the segment's start to the first word
        (
            "x a b c",
            [
                ("x", 0.0, 0.5, None),
                ("a", 0.5, 1.0, 0.5),
                ("b", 1.5, 2.0, 0.5),
                ("c", 2.5, 3.0, 0.5),
            ],
        ),
        # insert in the middle: the gap between the neighbours, shared
        (
            "a x y b c",
            [
                ("a", 0.5, 1.0, 0.5),
                ("x", 1.0, 1.25, None),
                ("y", 1.25, 1.5, None),
                ("b", 1.5, 2.0, 0.5),
                ("c", 2.5, 3.0, 0.5),
            ],
        ),
        # insert at the end: up to the segment's end
        (
            "a b c x",
            [
                ("a", 0.5, 1.0, 0.5),
                ("b", 1.5, 2.0, 0.5),
                ("c", 2.5, 3.0, 0.5),
                ("x", 3.0, 4.0, None),
            ],
        ),
        # delete
        ("a c", [("a", 0.5, 1.0, 0.5), ("c", 2.5, 3.0, 0.5)]),
        # emptied text
        ("   ", []),
    ],
)
def test_rebuild_words(text, expected):
    seg = _segment(text, *ABC)
    before = json.dumps(seg)
    assert _times(render.rebuild_words(seg)) == expected
    assert json.dumps(seg) == before  # the segment itself is left alone


def test_rebuild_words_keeps_starts_rising():
    # Overlapping words: the gap for "x" runs backwards, so it is empty, and
    # "b" may not start before "x".
    seg = _segment("a x b", ("a", 0.5, 1.2), ("b", 1.0, 2.0))
    words = render.rebuild_words(seg)
    assert _times(words) == [
        ("a", 0.5, 1.2, 0.5),
        ("x", 1.2, 1.2, None),
        ("b", 1.2, 2.0, 0.5),
    ]


def test_an_emptied_segment_is_left_out_of_the_files_but_kept_in_the_json(
    stt_batch, tmp_path
):
    server = stt_batch()
    doc = _stub_document()
    doc["segments"][1]["text"] = ""
    source = tmp_path / "talk.json"
    _write_json(source, doc)
    b = tmp_path / "b"
    reply = _render(
        server,
        transcript=str(source),
        outputs=["json", "premiere", "srt", "txt"],
        out_dir=str(b),
    )
    assert reply["event"] == "rendered", reply
    rendered = json.loads(_read(reply["files"]["json"]))
    assert len(rendered["segments"]) == 4
    assert rendered["segments"][1]["words"] == []
    assert rendered["segments"][1]["start"] == doc["segments"][1]["start"]
    premiere = json.loads(_read(reply["files"]["premiere"]))
    assert len(premiere["segments"]) == 3
    assert "Thanks" not in _read(reply["files"]["srt"])
    assert "Thanks" not in _read(reply["files"]["txt"])
    # The JSON it wrote renders again.
    again = _render(
        server,
        transcript=reply["files"]["json"],
        outputs=["srt"],
        out_dir=str(tmp_path / "c"),
    )
    assert again["event"] == "rendered", again
    assert _read(again["files"]["srt"]) == _read(reply["files"]["srt"])


# ---------------------------------------------------------------------------
# Speaker names
# ---------------------------------------------------------------------------


def test_speaker_names_with_overwrite_are_saved(stt_batch, talk, tmp_path):
    server = stt_batch()
    a = tmp_path / "a"
    done = _job(server, path=talk, diarize=True, out_dir=str(a))
    reply = _render(
        server,
        transcript=done["files"]["json"],
        outputs=["premiere", "txt"],
        speaker_names={"S1": "  Ada "},
        overwrite=True,
    )
    assert reply["event"] == "rendered", reply
    assert reply["warnings"] == []
    assert reply["files"] == {
        "premiere": done["files"]["premiere"],
        "txt": done["files"]["txt"],
    }
    premiere = json.loads(_read(done["files"]["premiere"]))
    assert [s["name"] for s in premiere["speakers"]] == ["Ada", "Speaker 2"]
    assert _read(done["files"]["txt"]).startswith("[0:00:00] Ada: Hello")
    saved = json.loads(_read(done["files"]["json"]))
    assert saved["speakers"] == [
        {"id": "S1", "name": "Ada"},
        {"id": "S2", "name": "Speaker 2"},
    ]
    assert not [n for n in os.listdir(a) if n.endswith(".tmp")]


def test_speaker_names_without_overwrite_are_not_saved(stt_batch, talk, tmp_path):
    server = stt_batch()
    a, b = tmp_path / "a", tmp_path / "b"
    b.mkdir()
    done = _job(server, path=talk, diarize=True, out_dir=str(a), outputs=["json"])
    source = done["files"]["json"]
    before = _read_bytes(source)
    reply = _render(
        server,
        transcript=source,
        outputs=["json", "premiere", "txt"],
        speaker_names={"S1": "Ada"},
        out_dir=str(b),
    )
    assert reply["event"] == "rendered", reply
    assert reply["warnings"] == [
        (
            f"the speaker names were not saved in '{source}'; "
            'pass "overwrite": true to save them'
        )
    ]
    premiere = json.loads(_read(reply["files"]["premiere"]))
    assert premiere["speakers"][0]["name"] == "Ada"
    assert "Ada: " in _read(reply["files"]["txt"])
    assert json.loads(_read(reply["files"]["json"]))["speakers"][0]["name"] == "Ada"
    assert _read_bytes(source) == before


def test_overwrite_replaces_a_file_and_leaves_no_temporary_file(
    stt_batch, talk, tmp_path
):
    server = stt_batch()
    a = tmp_path / "a"
    done = _job(server, path=talk, out_dir=str(a), outputs=["srt"])
    srt = done["files"]["srt"]
    original = _read(srt)
    with open(srt, "w", encoding="utf-8") as f:
        f.write("old")
    reply = _render(
        server, transcript=done["files"]["json"], outputs=["srt"], overwrite=True
    )
    assert reply["event"] == "rendered", reply
    assert _read(srt) == original
    assert sorted(os.listdir(a)) == ["talk.json", "talk.srt"]


def test_overwrite_replaces_a_symlink_instead_of_writing_through_it(tmp_path):
    target = tmp_path / "elsewhere.txt"
    target.write_text("keep")
    link = tmp_path / "talk.srt"
    link.symlink_to(target)
    render.write_atomic(str(link), "new", replace=True)
    assert not link.is_symlink()
    assert link.read_text() == "new"
    assert target.read_text() == "keep"
    assert sorted(os.listdir(tmp_path)) == ["elsewhere.txt", "talk.srt"]


def test_without_overwrite_a_file_that_appeared_is_never_replaced(tmp_path):
    path = tmp_path / "talk.srt"
    path.write_text("theirs")
    with pytest.raises(render.RenderError, match="already exists"):
        render.write_atomic(str(path), "mine", replace=False)
    assert path.read_text() == "theirs"
    assert os.listdir(tmp_path) == ["talk.srt"]


# ---------------------------------------------------------------------------
# Refusals: nothing is written
# ---------------------------------------------------------------------------


def _refusals(folder) -> list[tuple[dict, str]]:
    """``(request, message)`` for each request that must be refused."""
    json_path = os.path.join(folder, "talk.json")

    def bad(name: str, contents: str) -> str:
        path = os.path.join(folder, name)
        with open(path, "w", encoding="utf-8") as f:
            f.write(contents)
        return path

    no_json = bad("notes.json", "not json")
    no_format = bad("other.json", json.dumps({"segments": []}))
    v2 = _stub_document()
    v2["version"] = 2
    v2_path = bad("v2.json", json.dumps(v2))
    v_bool = _stub_document()
    v_bool["version"] = True
    v_bool_path = bad("vbool.json", json.dumps(v_bool))
    malformed = _stub_document()
    malformed["segments"][3]["words"][1]["start"] = "1.0"
    malformed_path = bad("malformed.json", json.dumps(malformed))
    bad_speaker = _stub_document()
    bad_speaker["segments"][0]["speaker"] = "S7"
    bad_speaker_path = bad("badspeaker.json", json.dumps(bad_speaker))
    missing_key = _stub_document()
    del missing_key["failed"]
    missing_key_path = bad("nofailed.json", json.dumps(missing_key))
    no_speakers_path = bad("plain.json", json.dumps(_stub_document(speakers=False)))
    missing = os.path.join(folder, "missing.json")
    srt = os.path.join(folder, "talk.srt")
    ok = {"transcript": json_path, "outputs": ["srt"], "out_dir": str(folder)}
    return [
        (
            {**ok, "speaker_names": {"S9": "Ada"}, "overwrite": True},
            "unknown speaker ids ['S9']; valid: S1, S2",
        ),
        (
            {
                **ok,
                "transcript": no_speakers_path,
                "speaker_names": {"S1": "Ada"},
            },
            (
                "unknown speaker ids ['S1']; valid: none (this transcript has no "
                "speakers)"
            ),
        ),
        (
            {**ok, "speaker_names": {"S1": " "}},
            "'speaker_names' must map speaker ids to non-empty names",
        ),
        (
            {**ok, "speaker_names": ["S1"]},
            "'speaker_names' must map speaker ids to non-empty names",
        ),
        (
            ok,
            (
                f"the output file '{srt}' already exists; "
                'pass "overwrite": true to replace it'
            ),
        ),
        (
            {**ok, "outputs": ["json"]},
            (
                f"the output file '{json_path}' already exists; "
                'pass "overwrite": true to replace it'
            ),
        ),
        ({**ok, "transcript": no_json}, f"'{no_json}' is not valid JSON: "),
        (
            {**ok, "transcript": no_format},
            (
                f"'{no_format}' is not an stt-batch transcript "
                '(no "format": "named-pipes/stt-batch")'
            ),
        ),
        (
            {**ok, "transcript": v2_path},
            f"'{v2_path}' has transcript version 2; this server reads version 1",
        ),
        (
            {**ok, "transcript": v_bool_path},
            (
                f"'{v_bool_path}' has transcript version true; this server reads "
                "version 1"
            ),
        ),
        (
            {**ok, "transcript": malformed_path},
            (
                f"'{malformed_path}' is not a valid transcript: "
                "segments[3].words[1].start must be a number"
            ),
        ),
        (
            {**ok, "transcript": bad_speaker_path},
            (
                f"'{bad_speaker_path}' is not a valid transcript: "
                "segments[0].speaker must be null or one of the speakers' ids"
            ),
        ),
        (
            {**ok, "transcript": missing_key_path},
            f"'{missing_key_path}' is not a valid transcript: failed is missing",
        ),
        (
            {**ok, "transcript": "talk.json"},
            (
                "'transcript' must be an absolute path: the server's working "
                "directory is not the client's"
            ),
        ),
        ({**ok, "transcript": missing}, f"no readable transcript file at '{missing}'"),
        (
            {**ok, "transcript": str(folder)},
            f"no readable transcript file at '{folder}'",
        ),
        (
            {k: v for k, v in ok.items() if k != "outputs"},
            "'outputs' must be a non-empty list of strings",
        ),
        ({**ok, "outputs": []}, "'outputs' must be a non-empty list of strings"),
        (
            {**ok, "outputs": ["srt", "docx"]},
            "unknown outputs ['docx']; valid: json, premiere, srt, vtt, txt",
        ),
        ({**ok, "out_dir": "captions"}, "'out_dir' must be an absolute path"),
        ({**ok, "overwrite": "yes"}, "'overwrite' must be true or false"),
    ]


def test_bad_requests_are_refused_and_nothing_is_written(stt_batch, talk, tmp_path):
    server = stt_batch()
    a = tmp_path / "a"
    _job(server, path=talk, diarize=True, out_dir=str(a))
    refusals = _refusals(a)
    before = _snapshot(a)
    with ToolClient(server.name) as client:
        for request, message in refusals:
            reply = client.request("render", **request)
            assert reply["event"] == "error", request
            assert reply["message"].startswith(message), (request, reply["message"])
            if not message.endswith(": "):
                assert reply["message"] == message
            assert _snapshot(a) == before, request


# ---------------------------------------------------------------------------
# Answering while busy
# ---------------------------------------------------------------------------


def test_render_answers_while_a_job_runs(stt_batch, talk, tmp_path):
    server = stt_batch(step_delay_s=2.0)
    other = tmp_path / "other"
    other.mkdir()
    source = other / "talk.json"
    _write_json(source, _stub_document())
    busy = tmp_path / "busy"
    with ToolClient(server.name) as client:
        events = Events(client)
        queued = client.request("transcribe", path=talk, out_dir=str(busy))
        job_id = queued["job_id"]
        events.wait_for("job_started", job_id)

        reply = client.request("render", transcript=str(source), outputs=["srt", "txt"])
        assert reply["event"] == "rendered", reply
        assert os.path.isfile(reply["files"]["srt"])

        # The running job's own path is refused, even with overwrite.
        in_use = client.request(
            "render",
            transcript=str(source),
            outputs=["srt"],
            out_dir=str(busy),
            overwrite=True,
        )
        assert in_use["event"] == "error"
        busy_srt = os.path.join(busy, "talk.srt")
        assert in_use["message"] == (
            f"the output file '{busy_srt}' is in use by a queued or running job"
        )

        jobs = client.request("list_jobs")["jobs"]
        assert [(j["job_id"], j["state"]) for j in jobs] == [(job_id, "running")]
        assert not events.seen("job_done", job_id)
        assert client.request("cancel", job_id=job_id)["event"] == "cancelled"
    assert not os.path.exists(busy_srt)


def test_render_answers_after_the_model_failed_to_load(tmp_path, monkeypatch):
    monkeypatch.setenv("NAMED_PIPES_DIR", str(tmp_path))
    source = tmp_path / "talk.json"
    _write_json(source, _stub_document())
    config = STTBatchConfig(
        name=f"t{os.getpid()}sttrfail",
        backend="stub",
        backend_kwargs={"fail_load": "weights missing"},
        verbose=False,
    )
    request = {"transcript": str(source), "outputs": ["srt"], "req_id": 7}
    with STTBatchServer(config) as server:
        assert server.listen().wait(5), "the server kept running without a model"
        assert server.load_error is not None
        sent: list[tuple[str, int | None, dict]] = []
        server.send_event = lambda event, pid=None, **kw: sent.append((event, pid, kw))
        server._handle_render(request, None)  # no pid: ignored
        assert not (tmp_path / "talk.srt").exists()
        server._handle_render(request, 4242)
    assert len(sent) == 1
    event, pid, fields = sent[0]
    assert (event, pid, fields["req_id"]) == ("rendered", 4242, 7)
    assert fields["files"] == {"srt": str(tmp_path / "talk.srt")}
    assert (tmp_path / "talk.srt").is_file()


def test_a_failed_write_names_the_file_and_what_was_written(
    stt_batch, tmp_path, monkeypatch
):
    server = stt_batch()
    source = tmp_path / "talk.json"
    _write_json(source, _stub_document())
    real = render.write_atomic

    def write_atomic(path, text, *, replace):
        if path.endswith(".vtt"):
            raise PermissionError("denied")
        real(path, text, replace=replace)

    monkeypatch.setattr(render, "write_atomic", write_atomic)
    b = tmp_path / "b"
    reply = _render(
        server, transcript=str(source), outputs=["srt", "vtt", "txt"], out_dir=str(b)
    )
    srt, vtt = str(b / "talk.srt"), str(b / "talk.vtt")
    assert reply["event"] == "error"
    assert reply["message"] == (
        f"could not write '{vtt}': denied; already written: ['{srt}']"
    )
    assert sorted(os.listdir(b)) == ["talk.srt"]
