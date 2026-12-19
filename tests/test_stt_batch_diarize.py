"""
© 2025–2026, Stefan Webb. Some Rights Reserved.

Except where otherwise noted, this work is licensed under a
Creative Commons Attribution-ShareAlike 4.0 International License
https://creativecommons.org/licenses/by-sa/4.0/deed.en

Tests for speaker labels on a backend without diarization: assigning words
to the diarizer's turns, and jobs through a running server with a scripted
backend and the stub diarizer, which runs in a spawn child like pyannote.
The last test runs the real pyannote model, and skips without it.
"""

import importlib.util
import itertools
import json
import logging
import os
import sys
import threading
import time

import numpy as np
import psutil
import pydantic
import pytest

from named_pipes.paths import job_output_dir
from named_pipes.stt_batch import STTBatchConfig, STTBatchServer
from named_pipes.stt_batch.backends import (
    Capabilities,
    Segment,
    STTBatchBackend,
    TranscribeOptions,
    Word,
)
from named_pipes.stt_batch.diarize import Turn, assign_speakers, run_diarization
from named_pipes.tools.client import ToolClient

sf = pytest.importorskip("soundfile")

_names = itertools.count()


# ---------------------------------------------------------------------------
# assign_speakers
# ---------------------------------------------------------------------------


def _seg(*words: tuple[str, float, float], start=None, end=None, text=None):
    ws = [Word(w, s, e, 0.5) for w, s, e in words]
    return Segment(
        ws[0].start if start is None else start,
        ws[-1].end if end is None else end,
        text if text is not None else " ".join(w.word for w in ws),
        ws,
        language="en",
    )


TURNS = [Turn(0.0, 2.0, "A"), Turn(2.0, 4.0, "B")]


def test_each_word_gets_the_turn_containing_its_midpoint():
    # "b" spans the boundary but its midpoint (1.9) is in A.
    seg = _seg(("a", 0.1, 0.5), ("b", 1.6, 2.2), start=0.0, end=2.2, text="a, b.")
    [out] = assign_speakers(seg, TURNS)
    assert out.speaker == "A"
    assert out.text == "a, b."  # unsplit: the original text
    assert (out.start, out.end) == (0.0, 2.2)
    [out] = assign_speakers(_seg(("c", 2.0, 2.4)), TURNS)
    assert out.speaker == "B"


def test_a_segment_crossing_a_turn_boundary_is_split():
    seg = _seg(
        ("Hello", 0.5, 0.9),
        ("there.", 1.0, 1.5),
        ("Hi", 2.2, 2.5),
        ("back.", 2.6, 3.0),
        start=0.4,
        end=3.2,
        text="Hello there. Hi back.",
    )
    first, second = assign_speakers(seg, TURNS)
    assert (first.start, first.end, first.text, first.speaker) == (
        0.4,
        1.5,
        "Hello there.",
        "A",
    )
    assert (second.start, second.end, second.text, second.speaker) == (
        2.2,
        3.2,
        "Hi back.",
        "B",
    )
    assert first.words == seg.words[:2] and second.words == seg.words[2:]
    assert first.language == second.language == "en"


def test_a_word_in_a_gap_goes_to_the_nearest_turn_and_the_earlier_on_a_tie():
    turns = [Turn(0.0, 1.0, "A"), Turn(3.0, 4.0, "B")]
    [near_b] = assign_speakers(_seg(("x", 2.4, 2.6)), turns)  # mid 2.5
    assert near_b.speaker == "B"
    [near_a] = assign_speakers(_seg(("x", 1.2, 1.4)), turns)  # mid 1.3
    assert near_a.speaker == "A"
    [tie] = assign_speakers(_seg(("x", 1.9, 2.1)), turns)  # mid 2.0
    assert tie.speaker == "A"
    [after] = assign_speakers(_seg(("x", 5.0, 5.2)), turns)
    assert after.speaker == "B"


def test_a_stray_word_between_words_of_one_speaker_does_not_split():
    turns = [Turn(0.0, 1.0, "A"), Turn(1.0, 1.2, "B"), Turn(1.2, 3.0, "A")]
    seg = _seg(("one", 0.2, 0.6), ("two", 1.0, 1.2), ("three", 1.5, 2.0))
    [out] = assign_speakers(seg, turns)
    assert out.speaker == "A"
    assert out.text == "one two three"


def test_a_stray_first_or_last_word_splits():
    seg = _seg(("one", 1.5, 1.8), ("two", 2.2, 2.6), ("three", 3.0, 3.5))
    first, rest = assign_speakers(seg, TURNS)
    assert (first.text, first.speaker) == ("one", "A")
    assert (rest.text, rest.speaker) == ("two three", "B")
    seg = _seg(("one", 0.5, 0.8), ("two", 1.0, 1.4), ("three", 2.1, 2.5))
    head, last = assign_speakers(seg, TURNS)
    assert (head.text, head.speaker) == ("one two", "A")
    assert (last.text, last.speaker) == ("three", "B")


def test_no_turns_gives_unlabelled_segments():
    seg = _seg(("a", 0.1, 0.5), ("b", 2.5, 2.9))
    assert assign_speakers(seg, []) == [seg]
    assert assign_speakers(seg, [])[0].speaker is None


# ---------------------------------------------------------------------------
# Through a running server
# ---------------------------------------------------------------------------


def _words(text: str, start: float, end: float) -> list[Word]:
    parts = text.split()
    step = (end - start) / len(parts)
    return [
        Word(w, start + i * step, start + (i + 1) * step, 0.9)
        for i, w in enumerate(parts)
    ]


#: Two backend segments, cut at a silence, each holding a change of speaker
#: at 1.5 s and 4.5 s (the stub diarizer's default turns).
CONVERSATION = [
    Segment(
        0.0,
        2.9,
        "Hello and welcome. Thanks for having me.",
        _words("Hello and welcome.", 0.0, 1.4)
        + _words("Thanks for having me.", 1.6, 2.9),
    ),
    Segment(
        3.1,
        5.9,
        "Shall we begin? Yes, let's start.",
        _words("Shall we begin?", 3.1, 4.4) + _words("Yes, let's start.", 4.6, 5.9),
    ),
]


class FakeBackend(STTBatchBackend):
    """Sends :data:`CONVERSATION`; records what it was asked."""

    name = "fake"
    capabilities = Capabilities(diarization=False, confidence=True)
    license = "none"
    runtime = "python"
    description = "fake"

    def __init__(self, record: str | None = None, diarization: bool = False):
        super().__init__(None, {})
        self.record = record
        self.capabilities = Capabilities(diarization=diarization, confidence=True)
        self.calls: list[TranscribeOptions] = []
        self.child_alive: bool | None = None

    def load(self) -> None:
        pass

    def transcribe(self, audio, duration_s, options, ctx):
        self.calls.append(options)
        if self.record and os.path.exists(self.record):
            with open(self.record, encoding="utf-8") as f:
                self.child_alive = psutil.pid_exists(json.load(f)["pid"])
        for seg in CONVERSATION:
            ctx.segment(seg)


@pytest.fixture(autouse=True)
def no_ffmpeg(monkeypatch):
    monkeypatch.setattr("named_pipes.stt_batch.decode.find_ffmpeg", lambda: None)


@pytest.fixture
def talk(tmp_path):
    """A 7 s WAV file of quiet noise at 16 kHz."""
    path = tmp_path / "talk.wav"
    rng = np.random.default_rng(0)
    sf.write(path, (rng.standard_normal(7 * 16000) * 0.01).astype(np.float32), 16000)
    return str(path)


@pytest.fixture
def record(tmp_path):
    return str(tmp_path / "diarizer.json")


@pytest.fixture
def serve(tmp_path, monkeypatch):
    """``serve(backend, diarizer="stub", **diarizer_kwargs)``: a listening server."""
    pipes = tmp_path / "pipes"
    pipes.mkdir()
    monkeypatch.setenv("NAMED_PIPES_DIR", str(pipes))
    servers: list[STTBatchServer] = []

    def make(backend: STTBatchBackend, diarizer: str = "stub", **diarizer_kwargs):
        config = STTBatchConfig(
            name=f"t{os.getpid()}sttd{next(_names)}",
            backend="stub",
            diarizer=diarizer,
            diarizer_kwargs=diarizer_kwargs,
            verbose=False,
        )
        server = STTBatchServer(config, backend=backend)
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

    def wait(self, pred, timeout: float = 30) -> dict:
        def found():
            return next((m for m in self.items if pred(m)), None)

        with self._cond:
            assert self._cond.wait_for(found, timeout), "event did not arrive"
            return found()

    def end(self, job_id: str, timeout: float = 30) -> dict:
        return self.wait(
            lambda m: (
                m.get("job_id") == job_id
                and m["event"] in ("job_done", "error", "cancelled")
            ),
            timeout,
        )

    def of(self, job_id: str) -> list[dict]:
        with self._cond:
            return [
                m
                for m in self.items
                if m.get("job_id") == job_id and m["event"] != "job_queued"
            ]


def _run(server, **fields) -> tuple[dict, list[dict]]:
    with ToolClient(server.name) as client:
        events = Events(client)
        queued = client.request("transcribe", **fields)
        assert queued is not None and queued["event"] == "job_queued", queued
        end = events.end(queued["job_id"])
    return end, events.of(queued["job_id"])


def _segments(events: list[dict]) -> list[dict]:
    return [m for m in events if m["event"] == "segment"]


def _stages(events: list[dict]) -> list[str]:
    return [m["stage"] for m in events if m["event"] == "progress"]


def _files(folder: str) -> list[str]:
    return sorted(os.listdir(folder)) if os.path.isdir(folder) else []


def test_segments_files_and_result_carry_the_diarizers_speakers(serve, talk, record):
    backend = FakeBackend(record)
    server = serve(backend, record=record)
    done, events = _run(server, path=talk, diarize=True, num_speakers=2)
    assert done["event"] == "job_done", done

    stages = _stages(events)
    assert stages.index("decoding") < stages.index("diarizing")
    assert stages.index("diarizing") < stages.index("transcribing")
    diarizing = [m for m in events if m.get("stage") == "diarizing"]
    assert [(m["done_s"], m["total_s"]) for m in diarizing] == [
        (0.0, pytest.approx(7.0)),
        (pytest.approx(7.0), pytest.approx(7.0)),
    ]

    segments = _segments(events)
    assert [s["speaker"] for s in segments] == ["S1", "S2", "S1", "S2"]
    assert [s["text"] for s in segments] == [
        "Hello and welcome.",
        "Thanks for having me.",
        "Shall we begin?",
        "Yes, let's start.",
    ]
    assert [s["id"] for s in segments] == [0, 1, 2, 3]
    assert segments[0]["start"] == 0.0 and segments[-1]["end"] == 5.9
    assert segments[1]["start"] == pytest.approx(1.6)
    assert done["result"]["speakers"] == [
        {"id": "S1", "name": "Speaker 1"},
        {"id": "S2", "name": "Speaker 2"},
    ]
    assert backend.calls[0].diarize is True

    # The record file: num_speakers arrived, and the child had ended.
    with open(record, encoding="utf-8") as f:
        assert json.load(f)["num_speakers"] == 2
    assert backend.child_alive is False

    files = done["files"]
    with open(files["premiere"], encoding="utf-8") as f:
        premiere = json.load(f)
    uuids = [seg["speaker"] for seg in premiere["segments"]]
    assert len(set(uuids)) == 2
    assert all(isinstance(u, str) for u in uuids)
    with open(files["txt"], encoding="utf-8") as f:
        txt = f.read()
    assert "Speaker 1" in txt and "Speaker 2" in txt
    with open(files["srt"], encoding="utf-8") as f:
        cues = [c.split("\n", 2)[2] for c in f.read().strip().split("\n\n")]
    by_speaker = [{w["word"] for w in s["words"]} for s in segments]
    for cue in cues:
        owners = {
            i for i, words in enumerate(by_speaker) for w in cue.split() if w in words
        }
        speakers = {segments[i]["speaker"] for i in owners}
        assert len(speakers) == 1, cue
    with open(files["json"], encoding="utf-8") as f:
        doc = json.load(f)
    assert doc["speakers"] == done["result"]["speakers"]
    assert [s["speaker"] for s in doc["segments"]] == ["S1", "S2", "S1", "S2"]


def test_speakers_are_numbered_by_first_speech(serve, talk):
    turns = [[0.0, 1.5, "Z"], [1.5, 3.0, "A"], [3.0, 4.5, "Z"], [4.5, 6.0, "A"]]
    done, events = _run(serve(FakeBackend(), turns=turns), path=talk, diarize=True)
    assert [s["speaker"] for s in _segments(events)] == ["S1", "S2", "S1", "S2"]
    assert len(done["result"]["speakers"]) == 2


def test_a_backend_with_diarization_never_starts_the_diarizer(serve, talk, record):
    server = serve(FakeBackend(diarization=True), record=record)
    done, events = _run(server, path=talk, diarize=True)
    assert done["event"] == "job_done"
    assert "diarizing" not in _stages(events)
    assert not os.path.exists(record)


@pytest.fixture
def no_pyannote(monkeypatch):
    find_spec = importlib.util.find_spec
    monkeypatch.setattr(
        importlib.util,
        "find_spec",
        lambda name, *a: None if name == "pyannote.audio" else find_spec(name, *a),
    )


def test_pyannote_missing_is_refused_without_importing_torch(serve, talk, no_pyannote):
    if "torch" in sys.modules or "pyannote.audio" in sys.modules:
        pytest.skip("torch or pyannote.audio is already imported")
    server = serve(FakeBackend(), diarizer="pyannote")
    with ToolClient(server.name) as client:
        reply = client.request("transcribe", path=talk, diarize=True)
        jobs = client.request("list_jobs")["jobs"]
    assert reply["event"] == "error"
    assert "'fake'" in reply["message"]
    assert "pyannote.audio" in reply["message"]
    assert 'pip install "named-pipes[diarize]"' in reply["message"]
    assert jobs == []
    assert "torch" not in sys.modules and "pyannote.audio" not in sys.modules


def test_an_access_failure_says_how_to_get_access(serve, talk):
    backend = FakeBackend()
    server = serve(backend, fail_access=True, model="example/gated")
    end, events = _run(server, path=talk, diarize=True)
    assert end["event"] == "error"
    assert "https://huggingface.co/example/gated" in end["message"]
    assert "hf auth login" in end["message"]
    assert "HF_TOKEN" in end["message"]
    assert backend.calls == []
    assert _segments(events) == []
    assert _files(job_output_dir(server.name, end["job_id"])) == []


def test_a_failure_is_reported_without_the_token(serve, talk, caplog):
    token = "hf_abcdefghijklmnopqrstuvwxyz"
    backend = FakeBackend()
    server = serve(backend, fail=f"bad login with {token}")
    with caplog.at_level(logging.DEBUG):
        end, events = _run(server, path=talk, diarize=True)
        assert server.wait_idle(5)
    assert end["event"] == "error"
    assert end["message"].startswith("diarization failed:")
    assert "[redacted]" in end["message"]
    assert token not in end["message"]
    assert backend.calls == []
    assert _segments(events) == []
    assert caplog.records, "the failure was not logged"
    for rec in caplog.records:
        assert token not in rec.getMessage()
        if rec.exc_info:
            assert token not in logging.Formatter().formatException(rec.exc_info)


def test_cancel_while_diarizing_ends_the_child(serve, talk, record):
    backend = FakeBackend()
    server = serve(backend, delay_s=30, record=record)
    with ToolClient(server.name) as client:
        events = Events(client)
        job_id = client.request("transcribe", path=talk, diarize=True)["job_id"]
        events.wait(lambda m: m.get("stage") == "diarizing")
        deadline = time.monotonic() + 30
        while not os.path.exists(record) and time.monotonic() < deadline:
            time.sleep(0.05)
        time.sleep(0.1)  # the child has finished writing the record
        with open(record, encoding="utf-8") as f:
            pid = json.load(f)["pid"]
        assert psutil.pid_exists(pid)
        assert client.request("cancel", job_id=job_id)["event"] == "cancelled"
        end = events.end(job_id)
        deadline = time.monotonic() + 5
        while psutil.pid_exists(pid) and time.monotonic() < deadline:
            time.sleep(0.05)
        assert not psutil.pid_exists(pid)
        assert server.wait_idle(5)
    assert end["event"] == "cancelled"
    assert _segments(events.of(job_id)) == []
    assert backend.calls == []
    assert _files(job_output_dir(server.name, job_id)) == []


def test_no_turns_leaves_segments_unlabelled_with_a_warning(serve, talk):
    done, events = _run(serve(FakeBackend(), turns=[]), path=talk, diarize=True)
    assert done["event"] == "job_done"
    assert {s["speaker"] for s in _segments(events)} == {None}
    assert done["result"]["speakers"] == []
    assert any("no speakers were found" in w for w in done["result"]["warnings"])


def test_components_config_and_validation(serve):
    server = serve(FakeBackend())
    with ToolClient(server.name) as client:
        components = client.request("list_components")["components"]
        config = client.request("get_config")
    pyannote = components["diarizer"]["pyannote"]
    assert pyannote["license"] == (
        "CC-BY-4.0 weights (gated on Hugging Face); pyannote.audio MIT"
    )
    assert pyannote["runtime"] == "torch"
    assert pyannote["default_model"] == "pyannote/speaker-diarization-community-1"
    assert pyannote["description"]
    stub = components["diarizer"]["stub"]
    assert (stub["license"], stub["runtime"], stub["default_model"]) == (
        "Apache-2.0",
        "python",
        None,
    )
    assert config["diarizer"] == "stub"
    assert config["diarizer_kwargs"] == {}
    with pytest.raises(pydantic.ValidationError, match="pyannote"):
        STTBatchConfig(diarizer="nope")


# ---------------------------------------------------------------------------
# The real model
# ---------------------------------------------------------------------------


def _sample() -> str | None:
    try:
        from pyannote.audio.sample import SAMPLE_FILE
    except Exception:
        return os.environ.get("NAMED_PIPES_DIARIZE_SAMPLE")
    return str(SAMPLE_FILE)


def test_pyannote_finds_two_speakers_in_its_sample():
    if importlib.util.find_spec("pyannote") is None:
        pytest.skip("pyannote.audio is not installed")
    if importlib.util.find_spec("pyannote.audio") is None:
        pytest.skip("pyannote.audio is not installed")
    path = _sample()
    if not path or not os.path.isfile(path):
        pytest.skip("no two-voice recording (set NAMED_PIPES_DIARIZE_SAMPLE)")
    from named_pipes.stt_batch import decode
    from named_pipes.tools.jobs import JobFailed

    audio = decode.decode_file(path, threading.Event(), lambda d, t: None)
    assert audio is not None
    try:
        turns = run_diarization("pyannote", {}, audio.samples, None, threading.Event())
    except JobFailed as exc:
        if "hf auth login" in str(exc):
            pytest.skip("no access to the pyannote model")
        raise
    assert turns is not None
    assert len({t.speaker for t in turns}) == 2
