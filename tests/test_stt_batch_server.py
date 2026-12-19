"""
© 2025–2026, Stefan Webb. Some Rights Reserved.

Except where otherwise noted, this work is licensed under a
Creative Commons Attribution-ShareAlike 4.0 International License
https://creativecommons.org/licenses/by-sa/4.0/deed.en

Tests for the stt-batch server: the events a job sends, the files it writes,
refusals and warnings, failed spans, silence, cancelling and cpipe. Real
FIFOs, stub backend, WAV files written with soundfile (no ffmpeg needed:
find_ffmpeg is patched out unless a test asks for it).
"""

import importlib.util
import itertools
import json
import os
import tempfile
import threading

import numpy as np
import pydantic
import pytest

from named_pipes.app import cli
from named_pipes.paths import job_output_dir
from named_pipes.stt_batch import STTBatchConfig, STTBatchServer, STTBatchState
from named_pipes.stt_batch import server as stt_batch_server
from named_pipes.stt_batch.backends import (
    STUB_DURATION_S,
    STUB_SEGMENTS,
    Capabilities,
    JobContext,
    Segment,
    STTBatchBackend,
    TranscribeOptions,
    Word,
)
from named_pipes.tools.client import ToolClient

sf = pytest.importorskip("soundfile")

_names = itertools.count()


class Scripted(STTBatchBackend):
    """A backend whose transcribe is the test's ``script(ctx)``."""

    name = "scripted"
    capabilities = Capabilities(diarization=True, confidence=True)
    license = "none"
    runtime = "python"
    description = "scripted"

    def __init__(self, script):
        super().__init__(None, {})
        self.script = script

    def load(self) -> None:
        pass

    def transcribe(self, audio, duration_s, options: TranscribeOptions, ctx):
        self.script(ctx)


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

    def make(backend: STTBatchBackend | None = None, **backend_kwargs):
        config = STTBatchConfig(
            name=f"t{os.getpid()}sttb{next(_names)}",
            backend="stub",
            backend_kwargs=backend_kwargs,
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

    def end(self, job_id: str, timeout: float = 5) -> dict:
        """The job's last event: job_done, error or cancelled."""

        def found():
            return next(
                (
                    m
                    for m in self.items
                    if m.get("job_id") == job_id
                    and m["event"] in ("job_done", "error", "cancelled")
                ),
                None,
            )

        with self._cond:
            assert self._cond.wait_for(found, timeout), f"{job_id} did not end"
            return found()

    def of(self, job_id: str) -> list[dict]:
        """The job's events after job_queued."""
        with self._cond:
            return [
                m
                for m in self.items
                if m.get("job_id") == job_id and m["event"] != "job_queued"
            ]


def _transcribe(client: ToolClient, **fields) -> dict:
    reply = client.request("transcribe", **fields)
    assert reply is not None
    return reply


def _run(server, **fields) -> tuple[dict, list[dict]]:
    """Run one job to its end: its last event and all its events."""
    with ToolClient(server.name) as client:
        events = Events(client)
        queued = _transcribe(client, **fields)
        assert queued["event"] == "job_queued", queued
        end = events.end(queued["job_id"])
    return end, events.of(queued["job_id"])


def _read(path: str) -> str:
    with open(path, encoding="utf-8") as f:
        return f.read()


def _files(folder: str) -> list[str]:
    return sorted(os.listdir(folder)) if os.path.isdir(folder) else []


# ---------------------------------------------------------------------------
# A job from start to end
# ---------------------------------------------------------------------------


def test_events_in_order(stt_batch, talk):
    server = stt_batch()
    done, events = _run(server, path=talk, diarize=True)
    names = [m["event"] for m in events]
    assert names[0] == "job_started"
    assert names[-1] == "job_done"
    assert events[0]["backend"] == "stub"
    assert events[0]["duration_s"] == pytest.approx(7.0)
    stages = [m["stage"] for m in events if m["event"] == "progress"]
    assert stages[0] == "decoding"
    assert stages[-1] == "writing"
    assert stages.index("transcribing") > stages.index("decoding")
    # Segments come after transcribing starts and before writing.
    first_segment = names.index("segment")
    last_segment = len(names) - 1 - names[::-1].index("segment")
    progress = [i for i, m in enumerate(events) if m["event"] == "progress"]
    transcribing = [i for i in progress if events[i]["stage"] == "transcribing"]
    writing = [i for i in progress if events[i]["stage"] == "writing"]
    assert transcribing[0] < first_segment and last_segment < writing[0]
    segments = [m for m in events if m["event"] == "segment"]
    assert [s["id"] for s in segments] == list(range(len(STUB_SEGMENTS)))
    starts = [s["start"] for s in segments]
    assert starts == sorted(starts)
    assert [s["speaker"] for s in segments] == ["S1", "S2", "S1", "S2"]
    assert {s["language"] for s in segments} == {"en"}
    for seg in segments:
        assert seg["end"] >= seg["start"] >= 0
        assert seg["words"]
        for w in seg["words"]:
            assert set(w) == {"word", "start", "end", "confidence"}
            assert w["end"] >= w["start"]
    confidences = {w["confidence"] for s in segments for w in s["words"]}
    assert None in confidences and len(confidences) > 1

    result = done["result"]
    assert result["n_segments"] == len(STUB_SEGMENTS)
    assert result["duration_s"] == pytest.approx(7.0)
    assert result["language"] == "en"
    assert result["speakers"] == [
        {"id": "S1", "name": "Speaker 1"},
        {"id": "S2", "name": "Speaker 2"},
    ]
    assert result["failed"] == []
    assert result["warnings"] == []
    assert set(done["files"]) == {"json", "premiere", "srt", "vtt", "txt"}
    folder = job_output_dir(server.name, done["job_id"])
    assert _files(folder) == [
        "talk.json",
        "talk.premiere.json",
        "talk.srt",
        "talk.txt",
        "talk.vtt",
    ]
    for path in done["files"].values():
        assert os.path.dirname(path) == folder
    doc = json.loads(_read(done["files"]["json"]))
    assert doc["source"] == talk
    assert doc["speakers"] == result["speakers"]
    assert [s["text"] for s in doc["segments"]] == [s["text"] for s in segments]
    assert done["rtf"] == pytest.approx(done["seconds"] / done["result"]["duration_s"])


def test_without_diarize_speakers_are_null(stt_batch, talk):
    done, events = _run(stt_batch(), path=talk, outputs=["txt"])
    segments = [m for m in events if m["event"] == "segment"]
    assert {s["speaker"] for s in segments} == {None}
    assert done["result"]["speakers"] == []
    assert set(done["files"]) == {"json", "txt"}
    assert _read(done["files"]["txt"]).startswith("[0:00:00] Hello")


def test_a_short_file_scales_the_stub_transcript(stt_batch, tmp_path):
    path = tmp_path / "short.wav"
    sf.write(path, np.zeros(3 * 16000, np.float32), 16000)
    _, events = _run(stt_batch(), path=str(path))
    ends = [w["end"] for m in events if m["event"] == "segment" for w in m["words"]]
    assert max(ends) <= 3.0
    assert max(ends) == pytest.approx(STUB_SEGMENTS[-1].end * 3.0 / STUB_DURATION_S)


def test_cpipe_transcribe_waits_for_job_done(stt_batch, talk, tmp_path, capsys):
    server = stt_batch()
    out_dir = tmp_path / "out"
    fields = {"path": talk, "outputs": ["premiere", "srt"], "out_dir": str(out_dir)}
    cli.main([server.name, "transcribe", "-j", json.dumps(fields)])
    out = capsys.readouterr().out.splitlines()
    assert len(out) == 1
    done = json.loads(out[0])
    assert set(done["files"]) == {"json", "premiere", "srt"}
    for path in done["files"].values():
        assert os.path.isfile(path)
    assert done["files"]["premiere"] == str(out_dir / "talk.premiere.json")


# ---------------------------------------------------------------------------
# Refusals and warnings
# ---------------------------------------------------------------------------


def test_requests_that_cannot_be_served_are_refused(stt_batch, talk, tmp_path):
    server = stt_batch(step_delay_s=0.3)
    taken = tmp_path / "taken"
    taken.mkdir()
    (taken / "talk.srt").write_text("mine")
    busy = tmp_path / "busy"
    with ToolClient(server.name) as client:
        events = Events(client)
        first = _transcribe(client, path=talk, out_dir=str(busy))
        assert first["event"] == "job_queued"
        refusals = {
            "relative": {"path": "talk.wav"},
            "missing": {"path": str(tmp_path / "missing.wav")},
            "out_dir": {"path": talk, "out_dir": "relative"},
            "outputs": {"path": talk, "outputs": ["docx"]},
            "outputs type": {"path": talk, "outputs": "srt"},
            "exists": {"path": talk, "out_dir": str(taken)},
            "in use": {"path": talk, "out_dir": str(busy)},
            "unsupported": {"path": talk, "language": "ja"},
            "malformed": {"path": talk, "language": "english!"},
            "num_speakers 0": {"path": talk, "num_speakers": 0},
            "num_speakers bool": {"path": talk, "num_speakers": True},
            "vocabulary": {"path": talk, "vocabulary": "x"},
            "diarize": {"path": talk, "diarize": "yes"},
        }
        replies = {k: _transcribe(client, **v) for k, v in refusals.items()}
        jobs = client.request("list_jobs")["jobs"]
        events.end(first["job_id"])
    assert [j["job_id"] for j in jobs] == [first["job_id"]]
    for reply in replies.values():
        assert reply["event"] == "error"
        assert "job_id" not in reply
    assert "absolute" in replies["relative"]["message"]
    assert "docx" in replies["outputs"]["message"]
    assert "premiere" in replies["outputs"]["message"]
    assert str(taken / "talk.srt") in replies["exists"]["message"]
    assert str(busy / "talk.json") in replies["in use"]["message"]
    assert "en, de, fr, es" in replies["unsupported"]["message"]
    assert "'en' or 'pt-BR'" in replies["malformed"]["message"]
    assert (taken / "talk.srt").read_text() == "mine"


def test_languages_match_by_full_code_or_first_subtag(stt_batch, talk, tmp_path):
    server = stt_batch()
    with ToolClient(server.name) as client:
        for i, code in enumerate(["en", "EN-gb", "de-DE"]):
            out = str(tmp_path / f"o{i}")
            reply = _transcribe(client, path=talk, language=code, out_dir=out)
            assert reply["event"] == "job_queued", code
    assert server.wait_idle(5)


@pytest.fixture
def no_pyannote(monkeypatch):
    """Report pyannote.audio as not installed."""
    find_spec = importlib.util.find_spec
    monkeypatch.setattr(
        importlib.util,
        "find_spec",
        lambda name, *a: None if name == "pyannote.audio" else find_spec(name, *a),
    )


def test_diarize_is_refused_without_diarization(stt_batch, talk, no_pyannote):
    server = stt_batch(capabilities={"diarization": False})
    assert server.config.diarizer == "pyannote"
    with ToolClient(server.name) as client:
        reply = _transcribe(client, path=talk, diarize=True)
    assert reply["event"] == "error"
    assert "'stub'" in reply["message"]
    assert 'pip install "named-pipes[diarize]"' in reply["message"]


def test_vocabulary_without_the_capability_is_ignored_with_a_warning(stt_batch, talk):
    server = stt_batch(capabilities={"vocabulary": False})
    with ToolClient(server.name) as client:
        events = Events(client)
        reply = _transcribe(client, path=talk, vocabulary=["Ada"])
        assert reply["event"] == "job_queued"
        assert len(reply["warnings"]) == 1
        assert "vocabulary" in reply["warnings"][0]
        events.end(reply["job_id"])


def test_num_speakers_without_diarize_is_ignored_with_a_warning(stt_batch, talk):
    server = stt_batch()
    with ToolClient(server.name) as client:
        events = Events(client)
        reply = _transcribe(client, path=talk, num_speakers=2)
        assert reply["event"] == "job_queued"
        assert len(reply["warnings"]) == 1
        assert "num_speakers" in reply["warnings"][0]
        events.end(reply["job_id"])


def test_a_failed_load_refuses_jobs(tmp_path, monkeypatch, talk):
    monkeypatch.setenv("NAMED_PIPES_DIR", str(tmp_path))
    config = STTBatchConfig(
        name=f"t{os.getpid()}sttbfail",
        backend="stub",
        backend_kwargs={"fail_load": "weights missing"},
        verbose=False,
    )
    with STTBatchServer(config) as server:
        assert server.listen().wait(5), "the server kept running without a model"
        assert "weights missing" in server.load_error
        assert server._state is STTBatchState.ERROR
        sent: list[tuple[str, int | None, dict]] = []
        server.send_event = lambda event, pid=None, **kw: sent.append((event, pid, kw))
        server._handle_transcribe({"path": talk, "req_id": 7}, 4242)
        server._handle_transcribe({"path": talk}, None)  # no pid: ignored
    assert len(sent) == 1
    event, pid, fields = sent[0]
    assert (event, pid, fields["req_id"]) == ("error", 4242, 7)
    assert "model failed to load: weights missing" in fields["message"]


def test_the_config_refuses_an_unknown_backend_and_a_relative_out_dir():
    with pytest.raises(pydantic.ValidationError, match="stub"):
        STTBatchConfig(backend="nope")
    with pytest.raises(pydantic.ValidationError):
        STTBatchConfig(out_dir="captions")


# ---------------------------------------------------------------------------
# Failed spans, silence and bad backend output
# ---------------------------------------------------------------------------


def test_a_failed_span_is_reported_and_the_job_goes_on(stt_batch, talk):
    done, events = _run(stt_batch(fail_span=True), path=talk)
    assert done["event"] == "job_done"
    failed = done["result"]["failed"]
    assert len(failed) == 1
    assert failed[0]["start"] == STUB_SEGMENTS[1].start
    assert failed[0]["message"]
    assert done["result"]["n_segments"] == len(STUB_SEGMENTS) - 1
    segments = [m for m in events if m["event"] == "segment"]
    assert [s["id"] for s in segments] == [0, 1, 2]
    doc = json.loads(_read(done["files"]["json"]))
    assert doc["failed"] == failed
    assert len(doc["segments"]) == 3


def test_when_every_span_fails_the_job_fails(stt_batch, talk):
    server = stt_batch(fail_all=True)
    end, _ = _run(server, path=talk)
    assert end["event"] == "error"
    assert "every span" in end["message"]
    assert "told to fail" in end["message"]
    assert _files(job_output_dir(server.name, end["job_id"])) == []


def test_no_speech_writes_only_the_json_file(stt_batch, talk):
    server = stt_batch(no_speech=True)
    done, events = _run(server, path=talk, outputs=["srt", "premiere"])
    assert done["event"] == "job_done"
    assert set(done["files"]) == {"json"}
    assert done["result"]["warnings"]
    assert done["result"]["n_segments"] == 0
    assert _files(job_output_dir(server.name, done["job_id"])) == ["talk.json"]
    assert json.loads(_read(done["files"]["json"]))["segments"] == []
    assert "segment" not in [m["event"] for m in events]


def _word(t):
    return [Word("x", t, t + 0.1, None)]


@pytest.mark.parametrize(
    "script",
    [
        lambda ctx: ctx.segment(Segment(1.0, 0.5, "x", _word(1.0))),
        lambda ctx: ctx.segment(Segment(-1.0, 0.5, "x", _word(0.0))),
        lambda ctx: ctx.segment(Segment(0.0, 0.5, "x", [])),
        lambda ctx: ctx.segment(Segment(0.0, 0.5, "x", [Word("x", 0.4, 0.2)])),
        lambda ctx: (
            ctx.segment(Segment(2.0, 2.5, "x", _word(2.0))),
            ctx.segment(Segment(1.0, 1.5, "x", _word(1.0))),
        ),
    ],
    ids=["end before start", "negative", "no words", "word backwards", "order"],
)
def test_invalid_backend_output_fails_the_job(stt_batch, talk, script):
    server = stt_batch(backend=Scripted(script))
    end, _ = _run(server, path=talk)
    assert end["event"] == "error"
    assert "the backend sent invalid output" in end["message"]
    assert _files(job_output_dir(server.name, end["job_id"])) == []


def test_speaker_labels_map_in_order_of_appearance_and_confidence_is_kept(
    stt_batch, talk
):
    def script(ctx: JobContext):
        ctx.language("de")
        for i, label in enumerate(["bob", "alice", "bob"]):
            ctx.segment(
                Segment(i, i + 0.5, "Hallo.", [Word("Hallo.", i, i + 0.5, 0.7)], label)
            )

    server = stt_batch(backend=Scripted(script))
    done, events = _run(server, path=talk, diarize=True)
    segments = [m for m in events if m["event"] == "segment"]
    assert [s["speaker"] for s in segments] == ["S1", "S2", "S1"]
    assert [s["language"] for s in segments] == ["de"] * 3
    assert segments[0]["words"][0]["confidence"] == 0.7
    assert done["result"]["language"] == "de"


def test_confidence_is_null_without_the_capability(stt_batch, talk):
    server = stt_batch(capabilities={"confidence": False})
    _, events = _run(server, path=talk)
    words = [w for m in events if m["event"] == "segment" for w in m["words"]]
    assert {w["confidence"] for w in words} == {None}


# ---------------------------------------------------------------------------
# Cancelling
# ---------------------------------------------------------------------------


def test_a_cancelled_job_leaves_no_files(stt_batch, talk, tmp_path):
    server = stt_batch(step_delay_s=0.5)
    temp = tempfile.gettempdir()
    before_tmp, before_temp = set(os.listdir(tmp_path)), set(os.listdir(temp))
    with ToolClient(server.name) as client:
        events = Events(client)
        job_id = _transcribe(client, path=talk)["job_id"]
        events.wait_for("segment", job_id)
        assert client.request("cancel", job_id=job_id)["event"] == "cancelled"
        assert server.wait_idle(2)
    names = [m["event"] for m in events.of(job_id)]
    assert names[-1] == "cancelled"
    assert not {"job_done", "error"} & set(names)
    assert _files(job_output_dir(server.name, job_id)) == []
    assert set(os.listdir(tmp_path)) == before_tmp
    new = set(os.listdir(temp)) - before_temp
    assert not [n for n in new if job_id in n or "talk" in n]


def test_a_job_cancelled_while_writing_leaves_no_files(stt_batch, talk, monkeypatch):
    server = stt_batch()
    holder: dict = {}

    def to_srt(doc):
        # Cancel once the json file is written, as a client would.
        server.jobs._handle_cancel({"job_id": holder["job_id"]}, None)
        return "x"

    monkeypatch.setitem(stt_batch_server._RENDERERS, "srt", to_srt)
    with ToolClient(server.name) as client:
        events = Events(client)
        reply = _transcribe(client, path=talk, outputs=["srt"])
        holder["job_id"] = reply["job_id"]
        end = events.end(reply["job_id"])
        assert server.wait_idle(2)
    assert end["event"] == "cancelled"
    assert _files(job_output_dir(server.name, reply["job_id"])) == []


# ---------------------------------------------------------------------------
# Writing
# ---------------------------------------------------------------------------


def test_a_file_created_after_queueing_is_not_overwritten(stt_batch, talk, monkeypatch):
    server = stt_batch()
    holder: dict = {}

    def to_srt(doc):
        # json and premiere are written by now; another program makes talk.srt.
        with open(holder["srt"], "w", encoding="utf-8") as f:
            f.write("theirs")
        return "x"

    monkeypatch.setitem(stt_batch_server._RENDERERS, "srt", to_srt)
    with ToolClient(server.name) as client:
        events = Events(client)
        reply = _transcribe(client, path=talk, outputs=["premiere", "srt"])
        folder = job_output_dir(server.name, reply["job_id"])
        holder["srt"] = os.path.join(folder, "talk.srt")
        end = events.end(reply["job_id"])
        assert server.wait_idle(2)
    assert end["event"] == "error"
    assert end["message"] == f"the output file '{holder['srt']}' already exists"
    assert _read(holder["srt"]) == "theirs"
    assert _files(folder) == ["talk.srt"]


# ---------------------------------------------------------------------------
# Describing the server
# ---------------------------------------------------------------------------


def test_list_components_describes_the_stub(stt_batch):
    server = stt_batch()
    server.backend.runtime = "python/test"
    with ToolClient(server.name) as client:
        reply = client.request("list_components")
    stub = reply["components"]["backend"]["stub"]
    assert stub["capabilities"] == {
        "diarization": True,
        "vocabulary": True,
        "confidence": True,
        "language_detection": True,
    }
    assert stub["license"] == "Apache-2.0"
    assert stub["runtime"] == "python/test"
    assert stub["default_model"] is None
    assert stub["languages"] == ["en", "de", "fr", "es"]


def test_get_config_and_interfaces(stt_batch):
    server = stt_batch(step_delay_s=0.0)
    with ToolClient(server.name) as client:
        config = client.request("get_config")
        interfaces = client.request("list_interfaces")["interfaces"]
    assert config["backend"] == "stub"
    assert config["backend_kwargs"] == {"step_delay_s": 0.0}
    assert config["out_dir"] is None
    assert {"jobs", "stt-batch"} <= set(interfaces)


def test_cpipe_builds_the_stt_batch_server(tmp_path, monkeypatch):
    monkeypatch.setenv("NAMED_PIPES_DIR", str(tmp_path))
    server = cli._make_server(
        "stt-batch",
        verbose=False,
        align=False,
        tts_model=None,
        tts_voice=None,
        isolate=False,
        no_speakers=False,
        stt_overrides=None,
        chat_overrides=None,
        amt_backend=None,
        stt_batch_backend="stub",
    )
    try:
        assert isinstance(server, STTBatchServer)
        assert server.backend.name == "stub"
        assert server.name == "stt-batch"
    finally:
        server.close()


def test_cpipe_help_lists_the_stt_batch_server():
    text = cli.build_parser().format_help()
    assert "amt, or stt-batch" in " ".join(text.split())  # help lines wrap
    assert "--stt-batch-backend" in text
    assert "cpipe --serve stt-batch" in text
    assert "cpipe stt-batch transcribe" in text
