"""
© 2025–2026, Stefan Webb. Some Rights Reserved.

Except where otherwise noted, this work is licensed under a
Creative Commons Attribution-ShareAlike 4.0 International License
https://creativecommons.org/licenses/by-sa/4.0/deed.en

Tests for the stt-batch ``parakeet`` backend: cutting a file at silences,
skipping silent pieces, shifting times, failed pieces, cancelling and word
confidences, with a fake model and the energy VAD; the default backend, lazy
imports and the platform check. The real-model test skips unless
parakeet-mlx is installed, the weights are in the Hugging Face cache, and
macOS ``say`` is available.
"""

import itertools
import json
import os
import shutil
import subprocess
import sys
import threading
from types import SimpleNamespace

import numpy as np
import pytest

from named_pipes.stt.pipeline import registry
from named_pipes.stt.pipeline.base import SAMPLE_RATE, WordTiming
from named_pipes.stt_batch import STTBatchConfig, STTBatchServer
from named_pipes.stt_batch.backends import (
    JobContext,
    ParakeetBackend,
    Segment,
    TranscribeOptions,
    _word_confidences,
)
from named_pipes.stt_batch.pieces import plan_pieces
from named_pipes.tools.client import ToolClient

REPO = "mlx-community/parakeet-tdt-0.6b-v3"
SENTENCE = (
    "The quick brown fox jumps over the lazy dog. Please book a table for two at seven."
)
PAD = int(0.2 * SAMPLE_RATE)
_names = itertools.count()


class _FakeCtx(JobContext):
    """Records every call, in order."""

    def __init__(self):
        self.cancel_event = threading.Event()
        self.calls: list[tuple] = []

    def progress(self, done_s, total_s):
        self.calls.append(("progress", done_s, total_s))

    def segment(self, seg: Segment):
        self.calls.append(("segment", seg))

    def failed(self, start, end, message):
        self.calls.append(("failed", start, end, message))

    def language(self, code):
        self.calls.append(("language", code))

    def of(self, kind: str) -> list[tuple]:
        return [c for c in self.calls if c[0] == kind]


def _sentence(k: int):
    """One sentence of two words, times relative to the piece."""
    tokens = [
        SimpleNamespace(text=f" word{k}", start=0.1, end=0.4, confidence=0.9),
        SimpleNamespace(text=" end", start=0.5, end=0.7, confidence=0.8),
        SimpleNamespace(text=".", start=0.7, end=0.8, confidence=1.0),
    ]
    return SimpleNamespace(text=f" word{k} end.", tokens=tokens)


def _fake_backend(recognize=None, **kwargs) -> ParakeetBackend:
    """A parakeet backend with the energy VAD and a recording fake model.

    ``backend.calls`` holds the samples of each model call.
    """
    backend = ParakeetBackend(None, {"vad": "energy", **kwargs})
    backend._vad = registry.build("vad", "energy")
    backend._vad.load()
    backend.calls = []

    def fake(samples):
        backend.calls.append(samples)
        if recognize is not None:
            return recognize(len(backend.calls))
        return [_sentence(len(backend.calls))]

    backend._recognize = fake
    return backend


def _tone(seconds: float) -> np.ndarray:
    t = np.arange(int(seconds * SAMPLE_RATE)) / SAMPLE_RATE
    return (0.3 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)


def _silence(seconds: float) -> np.ndarray:
    return np.zeros(int(seconds * SAMPLE_RATE), np.float32)


#: Three tone bursts, a short silence after the first and a 4.5 s silent
#: stretch after the second. With 2 s pieces, two pieces fall in the stretch.
SIGNAL = np.concatenate(
    [_tone(1.0), _silence(0.5), _tone(1.0), _silence(4.5), _tone(1.0), _silence(0.5)]
)
SILENT = [(1.0, 1.5), (2.5, 7.0), (8.0, 8.5)]


def _transcribe(backend: ParakeetBackend, audio: np.ndarray) -> _FakeCtx:
    ctx = _FakeCtx()
    backend.transcribe(audio, len(audio) / SAMPLE_RATE, TranscribeOptions(), ctx)
    return ctx


def _speech_pieces(backend: ParakeetBackend, audio: np.ndarray):
    vad = registry.build("vad", "energy")
    return [p for p in plan_pieces(audio, vad, backend.max_piece_s) if p.speech]


def test_long_input_is_cut_at_silences_and_times_count_from_file_start():
    backend = _fake_backend(max_piece_s=2.0)
    ctx = _transcribe(backend, SIGNAL)

    pieces = plan_pieces(SIGNAL, registry.build("vad", "energy"), 2.0)
    assert pieces[0].start == 0 and pieces[-1].end == len(SIGNAL)
    assert all(a.end == b.start for a, b in itertools.pairwise(pieces))
    for p in pieces[:-1]:
        cut = p.end / SAMPLE_RATE
        assert any(a < cut < b for a, b in SILENT), f"cut at {cut} s is not in silence"
    speech = [p for p in pieces if p.speech]
    assert len(speech) == 3 and len(pieces) > 3

    # One call per piece with speech, with that piece's samples and the pad.
    assert len(backend.calls) == 3
    for samples, p in zip(backend.calls, speech, strict=True):
        assert len(samples) == p.end - p.start + PAD
        np.testing.assert_array_equal(
            samples[: p.end - p.start], SIGNAL[p.start : p.end]
        )
        assert not samples[-PAD:].any()

    segments = [c[1] for c in ctx.of("segment")]
    assert [s.text for s in segments] == ["word1 end.", "word2 end.", "word3 end."]
    for seg, p in zip(segments, speech, strict=True):
        offset = p.start / SAMPLE_RATE
        assert [w.word for w in seg.words] == [seg.text.split()[0], "end."]
        assert seg.words[0].start == pytest.approx(offset + 0.1)
        assert seg.words[1].end == pytest.approx(offset + 0.8)
        assert seg.start == seg.words[0].start and seg.end == seg.words[-1].end
        assert seg.speaker is None and seg.language is None
    assert segments[2].start > 6.0

    done = [c[1] for c in ctx.of("progress")]
    assert len(done) == len(pieces)
    assert all(a < b for a, b in itertools.pairwise(done))
    assert done[-1] == pytest.approx(len(SIGNAL) / SAMPLE_RATE)
    assert ctx.of("language") == [] and ctx.of("failed") == []


def test_a_piece_without_speech_never_reaches_the_model():
    # In a long file: the silent pieces are skipped but still count as progress.
    backend = _fake_backend(max_piece_s=2.0)
    ctx = _transcribe(backend, SIGNAL)
    silent = [p for p in plan_pieces(SIGNAL, backend._vad, 2.0) if not p.speech]
    assert silent
    # Every call is one of the speech pieces, so none holds only silence.
    assert len(backend.calls) == len(_speech_pieces(backend, SIGNAL))
    assert all(samples[:-PAD].any() for samples in backend.calls)
    for p in silent:
        assert ("progress", p.end / SAMPLE_RATE, len(SIGNAL) / SAMPLE_RATE) in ctx.calls

    # A short file that is all silence: one piece, no model call, no segment.
    backend = _fake_backend()
    ctx = _transcribe(backend, _silence(3.0))
    assert backend.calls == []
    assert ctx.of("segment") == []
    assert ctx.calls == [("progress", 3.0, 3.0)]


def test_empty_audio_only_reports_progress():
    backend = _fake_backend()
    ctx = _transcribe(backend, np.zeros(0, np.float32))
    assert backend.calls == []
    assert ctx.calls == [("progress", 0.0, 0.0)]


def test_a_failing_piece_is_reported_and_the_rest_transcribed():
    def recognize(n):
        if n == 2:
            raise RuntimeError("boom")
        return [_sentence(n)]

    backend = _fake_backend(recognize, max_piece_s=2.0)
    ctx = _transcribe(backend, SIGNAL)
    speech = _speech_pieces(backend, SIGNAL)
    assert len(backend.calls) == 3
    second = speech[1]
    assert ctx.of("failed") == [
        ("failed", second.start / SAMPLE_RATE, second.end / SAMPLE_RATE, "boom")
    ]
    assert [c[1].text for c in ctx.of("segment")] == ["word1 end.", "word3 end."]
    assert ctx.of("progress")[-1][1] == pytest.approx(len(SIGNAL) / SAMPLE_RATE)


def test_a_failure_without_a_message_is_named_by_its_type():
    def recognize(n):
        raise MemoryError

    backend = _fake_backend(recognize)
    ctx = _transcribe(backend, _tone(1.0))
    assert ctx.of("failed") == [("failed", 0.0, 1.0, "MemoryError")]


def test_cancel_stops_before_the_next_piece():
    ctx = _FakeCtx()

    def recognize(n):
        ctx.cancel_event.set()
        return [_sentence(n)]

    backend = _fake_backend(recognize, max_piece_s=2.0)
    backend.transcribe(SIGNAL, len(SIGNAL) / SAMPLE_RATE, TranscribeOptions(), ctx)
    assert len(backend.calls) == 1
    assert ctx.calls == []


def test_sentences_become_segments_in_order_inside_their_piece():
    def recognize(n):
        late = SimpleNamespace(
            text=" late",
            tokens=[SimpleNamespace(text=" late", start=0.9, end=1.3, confidence=0.5)],
        )
        early = SimpleNamespace(
            text=" early",
            tokens=[SimpleNamespace(text=" early", start=0.3, end=0.5, confidence=1)],
        )
        blank = SimpleNamespace(text=" ", tokens=[])
        return [late, blank, early]

    backend = _fake_backend(recognize)
    ctx = _transcribe(backend, _tone(1.0))
    late, early = (c[1] for c in ctx.of("segment"))
    # The padding pushed "late" past the file; it ends at the file's end.
    assert (late.start, late.end) == (pytest.approx(0.9), 1.0)
    # "early" can't start before the segment sent before it.
    assert early.start == pytest.approx(0.9) and early.words[0].start == early.start
    assert early.end >= early.start
    ctx = _FakeCtx()
    backend.transcribe(_tone(1.0), 1.0, TranscribeOptions(language="de"), ctx)
    assert {c[1].language for c in ctx.of("segment")} == {"de"}


def test_word_confidence_is_the_geometric_mean_of_its_tokens():
    tokens = [
        SimpleNamespace(text=" ab", confidence=0.25),
        SimpleNamespace(text="c", confidence=1.0),
        SimpleNamespace(text=" ", confidence=0.1),
        SimpleNamespace(text=" d", confidence=0.64),
        SimpleNamespace(text=" e"),
    ]
    words = [WordTiming("abc", 0, 1), WordTiming("d", 1, 2), WordTiming("e", 2, 3)]
    got = _word_confidences(tokens, words)
    assert got[0] == pytest.approx(0.5)
    assert got[1] == pytest.approx(0.64)
    assert got[2] is None


def test_options_are_checked():
    backend = ParakeetBackend(None, {})
    assert backend.model == REPO
    assert backend.max_piece_s == 120.0
    with pytest.raises(ValueError, match="max_piece_s"):
        ParakeetBackend(None, {"max_piece_s": 0})


def test_parakeet_is_chosen_by_name_not_by_default(monkeypatch):
    # The server's default on macOS is the mlx_audio backend.
    monkeypatch.setattr(sys, "platform", "darwin")
    assert STTBatchConfig().backend != "parakeet"
    by_name = STTBatchConfig(backend="parakeet")
    assert by_name.registry_entries()["model"].alias == "parakeet-v3"


def test_backend_imports_no_mlx():
    code = (
        "import sys\n"
        "from named_pipes.stt_batch.backends import ParakeetBackend\n"
        "from named_pipes.stt_batch import STTBatchConfig\n"
        "b = ParakeetBackend(None, {})\n"
        "ParakeetBackend.check_model('mlx-community/parakeet-tdt-0.6b-v2')\n"
        "STTBatchConfig(backend='parakeet')\n"
        "heavy = ('parakeet_mlx', 'mlx', 'silero_vad', 'onnxruntime')\n"
        "print([m for m in sys.modules if m.split('.')[0] in heavy])\n"
    )
    out = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )
    assert out.stdout.strip() == "[]"


@pytest.mark.parametrize(
    ("plat", "machine"), [("linux", "x86_64"), ("darwin", "x86_64")]
)
def test_load_refuses_a_platform_without_apple_silicon(monkeypatch, plat, machine):
    monkeypatch.setattr(sys, "platform", plat)
    monkeypatch.setattr("platform.machine", lambda: machine)
    with pytest.raises(RuntimeError, match="Apple silicon") as info:
        ParakeetBackend(None, {}).load()
    assert plat in str(info.value) and machine in str(info.value)


def test_parakeet_is_listed_with_its_licence_and_capabilities(tmp_path, monkeypatch):
    monkeypatch.setenv("NAMED_PIPES_DIR", str(tmp_path))
    config = STTBatchConfig(
        name=f"t{os.getpid()}sttbpk{next(_names)}", backend="stub", verbose=False
    )
    with STTBatchServer(config) as server:
        server.listen()
        assert server.wait_until_ready(5)
        with ToolClient(server.name) as client:
            reply = client.request("list_components")
    parakeet = reply["components"]["backend"]["parakeet"]
    assert parakeet["license"] == (
        "CC-BY-4.0 weights (credit NVIDIA); parakeet-mlx Apache-2.0"
    )
    assert parakeet["runtime"] == "mlx"
    assert parakeet["default_model"] == REPO
    assert parakeet["capabilities"] == {
        "diarization": False,
        "vocabulary": False,
        "confidence": True,
        "language_detection": False,
        "word_times": True,
    }
    assert len(parakeet["languages"]) == 25 and "en" in parakeet["languages"]


# ---------------------------------------------------------------------------
# The real model
# ---------------------------------------------------------------------------


def _cached() -> bool:
    try:
        from huggingface_hub import try_to_load_from_cache
    except ImportError:
        return False
    return isinstance(try_to_load_from_cache(REPO, "model.safetensors"), str)


@pytest.fixture
def speech_wav(tmp_path):
    # ImportError too: MLX fails to import without a Metal device (e.g. in CI).
    pytest.importorskip("parakeet_mlx", exc_type=ImportError)
    if shutil.which("say") is None:
        pytest.skip("macOS `say` not available")
    if not _cached():
        pytest.skip(f"{REPO} not in the Hugging Face cache")
    path = str(tmp_path / "fox.wav")
    subprocess.run(
        [
            "say",
            "-o",
            path,
            "--file-format=WAVE",
            "--data-format=LEI16@16000",
            SENTENCE,
        ],
        check=True,
    )
    return path


def test_real_model_transcribes_speech(speech_wav, tmp_path, monkeypatch):
    pipes = tmp_path / "pipes"
    pipes.mkdir()
    monkeypatch.setenv("NAMED_PIPES_DIR", str(pipes))
    config = STTBatchConfig(
        name=f"t{os.getpid()}sttbpkreal", backend="parakeet", verbose=False
    )
    done = threading.Event()
    end: dict = {}

    def on_event(msg: dict) -> None:
        if msg["event"] in ("job_done", "error") and "job_id" in msg:
            end.update(msg)
            done.set()

    with STTBatchServer(config) as server:
        server.listen()
        assert server.wait_until_ready(300), server.load_error
        with ToolClient(server.name) as client:
            client.on_any(on_event)
            reply = client.request("transcribe", path=speech_wav, language="en")
            assert reply["event"] == "job_queued", reply
            assert done.wait(300)
    assert end["event"] == "job_done", end
    with open(end["files"]["json"], encoding="utf-8") as f:
        doc = json.load(f)
    duration = end["result"]["duration_s"]
    segments = doc["segments"]
    assert segments and all(s["text"].strip() for s in segments)
    words = [w for s in segments for w in s["words"]]
    starts = [w["start"] for w in words]
    assert starts == sorted(starts)
    assert all(0 <= w["start"] <= w["end"] <= duration for w in words)
    assert "fox" in " ".join(s["text"] for s in segments).lower()
