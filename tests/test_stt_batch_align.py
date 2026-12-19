"""
© 2025–2026, Stefan Webb. Some Rights Reserved.

Except where otherwise noted, this work is licensed under a
Creative Commons Attribution-ShareAlike 4.0 International License
https://creativecommons.org/licenses/by-sa/4.0/deed.en

Tests for the stt-batch server's align command: the words are the given
text's, sentences become segments, a long file is cut and its text shared
among the pieces, refusals, failed pieces, cancelling and render. Real FIFOs,
the stub backend and an in-process fake aligner; one test runs qwen3 itself
and skips without it.
"""

import importlib.util
import itertools
import json
import os
import threading

import numpy as np
import pydantic
import pytest
from _stt_align_helpers import cached, word_clip

from named_pipes.stt.pipeline.base import WordTiming
from named_pipes.stt_batch import STTBatchConfig, STTBatchServer, aligning
from named_pipes.stt_batch.aligning import AlignerInfo
from named_pipes.tools.client import ToolClient

sf = pytest.importorskip("soundfile")

_names = itertools.count()

TEXT = "Hello and welcome. Thanks for having me. Shall we begin? Yes, let's start."
QWEN3_REPO = "mlx-community/Qwen3-ForcedAligner-0.6B-4bit"


def _info(max_audio_s=None, languages=None, requires=()) -> AlignerInfo:
    return AlignerInfo(
        name="fake",
        model="fake-model",
        max_audio_s=max_audio_s,
        languages=languages,
        requires=requires,
    )


class FakeAligner:
    """Spreads each share's words evenly over its audio, and records the calls.

    *fail_on* holds the indices of the calls that raise; ``"all"`` makes
    every call raise. *gate* is called before each piece is aligned.
    """

    def __init__(self, fail_on=(), gate=None):
        self.fail_on = fail_on
        self.gate = gate
        self.calls: list[tuple[int, str]] = []
        self.languages: list[str | None] = []
        self.stops = 0

    def factory(self, language):
        self.languages.append(language)
        return self

    def align(self, audio, text):
        k = len(self.calls)
        self.calls.append((len(audio), text))
        if self.gate is not None:
            self.gate()
        if self.fail_on == "all" or k in self.fail_on:
            raise RuntimeError(f"the fake failed on piece {k}")
        words = text.split()
        step = len(audio) / 16000 / len(words)
        return [WordTiming(w, i * step, (i + 1) * step) for i, w in enumerate(words)]

    def stop(self):
        self.stops += 1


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
    """``stt_batch(aligner=..., info=..., **backend_kwargs)``: a listening server."""
    pipes = tmp_path / "pipes"
    pipes.mkdir()
    monkeypatch.setenv("NAMED_PIPES_DIR", str(pipes))
    servers: list[STTBatchServer] = []

    def make(aligner=None, info=None, **backend_kwargs):
        config = STTBatchConfig(
            name=f"t{os.getpid()}stta{next(_names)}",
            backend="stub",
            backend_kwargs=backend_kwargs,
            verbose=False,
        )
        server = STTBatchServer(
            config,
            aligner_factory=None if aligner is None else aligner.factory,
            aligner_info=info,
        )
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


def _run(server, timeout: float = 5, **fields) -> tuple[dict, list[dict]]:
    """Run one align job to its end: its last event and all its events."""
    with ToolClient(server.name) as client:
        events = Events(client)
        queued = client.request("align", **fields)
        assert queued is not None and queued["event"] == "job_queued", queued
        end = events.end(queued["job_id"], timeout)
    server.wait_idle(5)
    return end, events.of(queued["job_id"])


def _doc(done: dict) -> dict:
    with open(done["files"]["json"], encoding="utf-8") as f:
        return json.load(f)


def _words(doc: dict) -> list[dict]:
    return [w for seg in doc["segments"] for w in seg["words"]]


# ---------------------------------------------------------------------------
# A job from start to end
# ---------------------------------------------------------------------------


def test_words_are_exactly_the_given_text(stt_batch, talk, tmp_path):
    aligner = FakeAligner()
    server = stt_batch(aligner, _info())
    text = "  It's  “quoted”, and—dashed;\nNEW line 42 "
    done, events = _run(server, path=talk, text=text, out_dir=str(tmp_path / "o"))
    assert done["event"] == "job_done", done
    assert events[0]["event"] == "job_started"
    assert events[0]["backend"] == "fake"
    doc = _doc(done)
    assert [w["word"] for w in _words(doc)] == text.split()
    assert doc["backend"] == "fake"
    assert doc["model"] == "fake-model"
    assert doc["language"] is None
    assert doc["speakers"] == []
    for seg in doc["segments"]:
        assert seg["speaker"] is None
        assert seg["language"] is None
    for w in _words(doc):
        assert w["confidence"] is None
    starts = [w["start"] for w in _words(doc)]
    assert starts == sorted(starts)
    assert sorted(done["files"]) == ["json", "premiere", "srt", "txt", "vtt"]
    # Short file: one piece, no backend, no transcribing stage.
    assert len(aligner.calls) == 1
    stages = [m["stage"] for m in events if m["event"] == "progress"]
    assert "transcribing" not in stages
    assert stages[-1] == "writing"
    assert "aligning" in stages


def test_sentences_become_segments(stt_batch, talk):
    server = stt_batch(FakeAligner(), _info())
    text = 'Hello there, world. How are you? "Fine!" said I and then'
    done, events = _run(server, path=talk, text=text, language="en")
    assert done["event"] == "job_done", done
    doc = _doc(done)
    assert [seg["text"] for seg in doc["segments"]] == [
        "Hello there, world.",
        "How are you?",
        '"Fine!"',
        "said I and then",
    ]
    assert [seg["id"] for seg in doc["segments"]] == [0, 1, 2, 3]
    assert all(seg["language"] == "en" for seg in doc["segments"])
    sent = [m for m in events if m["event"] == "segment"]
    assert [m["text"] for m in sent] == [seg["text"] for seg in doc["segments"]]
    assert done["result"]["n_segments"] == 4
    assert done["result"]["language"] == "en"


def test_a_long_file_is_cut_and_its_text_divided(stt_batch, talk):
    aligner = FakeAligner()
    server = stt_batch(aligner, _info(max_audio_s=3.0))
    done, events = _run(server, path=talk, text=TEXT)
    assert done["event"] == "job_done", done
    stages = [m["stage"] for m in events if m["event"] == "progress"]
    assert "transcribing" in stages
    assert "aligning" in stages
    assert stages.index("transcribing") < stages.index("aligning")
    assert len(aligner.calls) > 1
    assert all(n <= 3 * 16000 for n, _ in aligner.calls)
    assert " ".join(share for _, share in aligner.calls).split() == TEXT.split()
    assert [w["word"] for w in _words(_doc(done))] == TEXT.split()
    aligning_done = [
        m["done_s"]
        for m in events
        if m["event"] == "progress" and m["stage"] == "aligning"
    ]
    assert aligning_done[0] == 0.0
    assert aligning_done[-1] == pytest.approx(7.0)


def test_a_long_file_without_speech_fails(stt_batch, talk):
    server = stt_batch(FakeAligner(), _info(max_audio_s=3.0), no_speech=True)
    done, _ = _run(server, path=talk, text=TEXT)
    assert done["event"] == "error"
    assert "the backend heard no speech" in done["message"]
    assert "longer than 3 s" in done["message"]


def test_both_or_neither_text_is_refused(stt_batch, talk, tmp_path):
    server = stt_batch(FakeAligner(), _info())
    script = tmp_path / "script.txt"
    script.write_text("Hello there.", encoding="utf-8")
    latin1 = tmp_path / "latin1.txt"
    latin1.write_bytes("café crème".encode("latin-1"))
    blank = tmp_path / "blank.txt"
    blank.write_text(" \n\t ", encoding="utf-8")
    huge = tmp_path / "huge.txt"
    huge.write_bytes(b"a " * (5 * 1024 * 1024) + b"a")
    cases = [
        (
            {"text": "Hi.", "text_path": str(script)},
            "give either 'text' or 'text_path', not both",
        ),
        ({}, "'align' needs the script: give 'text' or 'text_path'"),
        ({"text": 42}, "'text' must be a string"),
        ({"text_path": "script.txt"}, "'text_path' must be an absolute path"),
        (
            {"text_path": str(tmp_path / "missing.txt")},
            f"no readable file at '{tmp_path / 'missing.txt'}'",
        ),
        ({"text_path": str(latin1)}, f"the text file '{latin1}' is not UTF-8"),
        ({"text_path": str(huge)}, f"the text file '{huge}' is larger than 10 MB"),
        ({"text_path": str(blank)}, "the text has no words"),
        ({"text": "   \n "}, "the text has no words"),
    ]
    with ToolClient(server.name) as client:
        events = Events(client)
        for fields, message in cases:
            reply = client.request("align", path=talk, **fields)
            assert reply is not None and reply["event"] == "error", (fields, reply)
            assert message in reply["message"], (fields, reply)
        # transcribe's own checks come with transcribe's messages.
        reply = client.request("align", path="talk.wav", text="Hi.")
        assert reply["event"] == "error"
        assert reply["message"].startswith("'path' must be an absolute path")
        reply = client.request("align", path=talk, text="Hi.", outputs=["doc"])
        assert reply["event"] == "error"
        assert reply["message"].startswith("unknown outputs ['doc']")
    assert not [m for m in events.items if m["event"] == "job_queued"]


def test_a_bom_is_dropped_and_the_file_is_read_once(stt_batch, talk, tmp_path):
    gate = threading.Event()
    aligner = FakeAligner(gate=lambda: gate.wait(5))
    server = stt_batch(aligner, _info())
    script = tmp_path / "script.txt"
    script.write_bytes("\ufeffRead once.".encode())
    with ToolClient(server.name) as client:
        events = Events(client)
        queued = client.request("align", path=talk, text_path=str(script))
        assert queued["event"] == "job_queued", queued
        script.write_text("Changed later.", encoding="utf-8")
        gate.set()
        done = events.end(queued["job_id"])
    assert done["event"] == "job_done", done
    assert [w["word"] for w in _words(_doc(done))] == ["Read", "once."]


def test_language_outside_the_aligners_list_is_refused(stt_batch, talk, tmp_path):
    aligner = FakeAligner()
    server = stt_batch(aligner, _info(languages=("en", "fr")))
    with ToolClient(server.name) as client:
        reply = client.request("align", path=talk, text="Hi.", language="xx")
        assert reply["event"] == "error"
        assert reply["message"] == (
            "aligner 'fake' does not support language 'xx'; supported: en, fr"
        )
        reply = client.request("align", path=talk, text="Hi.", language="e n")
        assert reply["event"] == "error"
        assert reply["message"].startswith("'language' must be a language code")
    done, _ = _run(server, path=talk, text="Hi.", language="en-GB")
    assert done["event"] == "job_done", done
    assert aligner.languages == ["en-GB"]


def test_an_aligner_without_a_list_of_codes_takes_any_language(stt_batch, talk):
    server = stt_batch(FakeAligner(), _info(languages=None))
    done, _ = _run(server, path=talk, text="Hi.", language="xx")
    assert done["event"] == "job_done", done


def test_registry_languages_count_only_when_all_are_codes():
    assert aligning._language_codes("zh, en, yue") == ("zh", "en", "yue")
    assert aligning._language_codes("English") is None
    assert aligning._language_codes("per model") is None
    assert aligning._language_codes("1,130 (romanised with uroman)") is None
    assert aligning._language_codes("") is None


def test_qwen3_info_comes_from_the_registry():
    info = aligning.aligner_info("qwen3")
    assert info.max_audio_s == 300.0
    assert info.languages is not None and "en" in info.languages
    assert info.requires == ("mlx-audio",)
    assert info.model == QWEN3_REPO
    assert aligning.aligner_info("ctc-en").max_audio_s is None
    assert aligning.aligner_info("ctc-en").languages is None


def test_a_missing_aligner_package_is_refused(stt_batch, talk, monkeypatch):
    server = stt_batch(FakeAligner(), _info(requires=("mlx-audio", "some-pkg")))
    real = importlib.util.find_spec

    def find_spec(name, *args):
        if name in ("mlx_audio", "some_pkg"):
            return None
        return real(name, *args)

    monkeypatch.setattr(importlib.util, "find_spec", find_spec)
    with ToolClient(server.name) as client:
        reply = client.request("align", path=talk, text="Hi.")
    assert reply["event"] == "error"
    assert reply["message"] == (
        "aligner 'fake' needs mlx-audio, some-pkg, which is not installed: "
        "pip install mlx-audio some-pkg"
    )


# ---------------------------------------------------------------------------
# Failures, cancelling and the aligner's life
# ---------------------------------------------------------------------------


def test_a_failed_piece_lands_in_failed(stt_batch, talk):
    aligner = FakeAligner(fail_on={1})
    server = stt_batch(aligner, _info(max_audio_s=3.0))
    done, _ = _run(server, path=talk, text=TEXT)
    assert done["event"] == "job_done", done
    failed = done["result"]["failed"]
    assert len(failed) == 1
    assert failed[0]["start"] == pytest.approx(1.5)
    assert failed[0]["end"] == pytest.approx(3.0)
    assert "the fake failed on piece 1" in failed[0]["message"]
    words = [w["word"] for w in _words(_doc(done))]
    lost = aligner.calls[1][1].split()
    assert words == [w for w in TEXT.split() if w not in lost]
    assert _doc(done)["failed"] == failed


def test_a_wrong_word_count_fails_the_piece(stt_batch, talk):
    class Short(FakeAligner):
        def align(self, audio, text):
            return super().align(audio, text)[:-1]

    server = stt_batch(Short(), _info())
    done, _ = _run(server, path=talk, text=TEXT)
    assert done["event"] == "error"
    assert done["message"] == (
        "every piece of the file failed to align: the aligner returned 12 words for 13"
    )


def test_when_every_piece_fails_the_job_fails(stt_batch, talk, tmp_path):
    aligner = FakeAligner(fail_on="all")
    server = stt_batch(aligner, _info(max_audio_s=3.0))
    out = tmp_path / "out"
    done, _ = _run(server, path=talk, text=TEXT, out_dir=str(out))
    assert done["event"] == "error"
    assert done["message"].startswith("every piece of the file failed to align: ")
    assert not out.exists() or not os.listdir(out)


def test_a_cancelled_align_leaves_no_files(stt_batch, talk, tmp_path):
    started, release = threading.Event(), threading.Event()

    def gate():
        started.set()
        release.wait(5)

    aligner = FakeAligner(gate=gate)
    server = stt_batch(aligner, _info(max_audio_s=3.0))
    out = tmp_path / "out"
    with ToolClient(server.name) as client:
        events = Events(client)
        queued = client.request("align", path=talk, text=TEXT, out_dir=str(out))
        assert queued["event"] == "job_queued", queued
        assert started.wait(5)
        client.request("cancel", job_id=queued["job_id"])
        release.set()
        end = events.end(queued["job_id"])
    assert end["event"] == "cancelled"
    assert server.wait_idle(5)
    assert len(aligner.calls) == 1  # cancelled between pieces
    assert not out.exists() or not os.listdir(out)
    assert aligner.stops == 1


def test_the_aligner_is_stopped_when_the_job_ends(stt_batch, talk):
    aligner = FakeAligner()
    server = stt_batch(aligner, _info(max_audio_s=3.0))
    done, _ = _run(server, path=talk, text=TEXT)
    assert done["event"] == "job_done"
    assert aligner.languages == [None]  # one handle for the whole job
    assert aligner.stops == 1

    failing = FakeAligner(fail_on="all")
    server = stt_batch(failing, _info())
    done, _ = _run(server, path=talk, text=TEXT)
    assert done["event"] == "error"
    assert failing.stops == 1


def test_align_and_transcribe_share_the_in_use_check(stt_batch, talk, tmp_path):
    release = threading.Event()
    server = stt_batch(FakeAligner(gate=lambda: release.wait(5)), _info())
    out = str(tmp_path / "out")
    with ToolClient(server.name) as client:
        events = Events(client)
        queued = client.request("align", path=talk, text=TEXT, out_dir=out)
        assert queued["event"] == "job_queued"
        for cmd, fields in (("transcribe", {}), ("align", {"text": "Hi."})):
            reply = client.request(cmd, path=talk, out_dir=out, **fields)
            assert reply["event"] == "error", reply
            assert "already exists or is in use" in reply["message"]
        release.set()
        assert events.end(queued["job_id"])["event"] == "job_done"


def test_render_reads_an_aligned_transcript(stt_batch, talk, tmp_path):
    server = stt_batch(FakeAligner(), _info())
    done, _ = _run(server, path=talk, text=TEXT, out_dir=str(tmp_path / "o"))
    assert done["event"] == "job_done", done
    with ToolClient(server.name) as client:
        reply = client.request(
            "render",
            transcript=done["files"]["json"],
            outputs=["srt", "premiere"],
            out_dir=str(tmp_path / "again"),
        )
    assert reply["event"] == "rendered", reply
    assert os.path.isfile(reply["files"]["srt"])


# ---------------------------------------------------------------------------
# Pure helpers and the config
# ---------------------------------------------------------------------------


def test_plan_cuts_prefers_the_widest_late_gap():
    # Gaps at 2 (wide, early), 6 (narrow, late) and 8 (wide, late).
    segments = [(0.0, 1.0), (3.0, 5.9), (6.1, 7.5), (8.5, 12.0)]
    assert aligning.plan_cuts(12.0, 10.0, segments) == [(0.0, 8.0), (8.0, 12.0)]
    # Nothing in the second half: the widest gap anywhere in the window.
    assert aligning.plan_cuts(12.0, 10.0, [(0.0, 1.0), (3.0, 12.0)]) == [
        (0.0, 2.0),
        (2.0, 12.0),
    ]
    # No gap at all: a hard cut at the limit.
    assert aligning.plan_cuts(25.0, 10.0, [(0.0, 25.0)]) == [
        (0.0, 10.0),
        (10.0, 20.0),
        (20.0, 25.0),
    ]
    assert aligning.plan_cuts(5.0, 10.0, []) == [(0.0, 5.0)]


def test_place_words_keeps_the_tokens_and_clamps_the_times():
    timings = [
        WordTiming("hello", -0.5, 0.2),
        WordTiming("world", 0.1, 0.05),
        WordTiming("x", 9.0, 9.5),
    ]
    words = aligning.place_words(["Hello,", "World!", "x"], timings, 10.0, 12.0)
    assert [w["word"] for w in words] == ["Hello,", "World!", "x"]
    assert [(w["start"], w["end"]) for w in words] == [
        (10.0, 10.2),
        (10.1, 10.1),
        (12.0, 12.0),
    ]
    with pytest.raises(ValueError):
        aligning.place_words(["a", "b"], timings[:1], 0.0, 1.0)


def test_config_aligner_is_validated_and_reported(stt_batch):
    with pytest.raises(pydantic.ValidationError, match="unknown aligner 'nope'"):
        STTBatchConfig(aligner="nope")
    server = stt_batch()
    with ToolClient(server.name) as client:
        config = client.request("get_config")
    assert config["aligner"] == "qwen3"


# ---------------------------------------------------------------------------
# The real aligner
# ---------------------------------------------------------------------------


def test_qwen3_aligns_a_short_recording(stt_batch, tmp_path):
    pytest.importorskip("mlx_audio")
    if not cached(QWEN3_REPO, "model.safetensors"):
        pytest.skip(f"{QWEN3_REPO} not in the Hugging Face cache")
    words = ["The", "quick", "brown", "fox", "jumps."]
    audio, _ = word_clip(words)
    path = tmp_path / "clip.wav"
    sf.write(path, audio, 16000)
    server = stt_batch()
    text = " ".join(words)
    done, _ = _run(server, timeout=300, path=str(path), text=text, language="en")
    assert done["event"] == "job_done", done
    got = _words(_doc(done))
    assert [w["word"] for w in got] == words
    starts = [w["start"] for w in got]
    assert starts == sorted(starts)
    assert starts[-1] > starts[0]
