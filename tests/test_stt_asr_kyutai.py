"""Tests for ``asr:kyutai`` (Kyutai STT on MLX via moshi-mlx).

The real-model tests skip unless the weights are in the Hugging Face cache,
macOS ``say`` is available, and either ``moshi_mlx`` imports in this
interpreter (in-process mode) or ``NAMED_PIPES_KYUTAI_PYTHON`` points at a
venv with moshi-mlx (worker mode).
"""

from __future__ import annotations

import importlib.util
import json
import os
import shutil
import struct
import subprocess
import sys
import tempfile

import numpy as np
import pytest
from _stt_timing_helpers import check_timings, replay

from named_pipes.stt.asr import kyutai as K
from named_pipes.stt.asr.kyutai import KyutaiASR

REPO_1B = "kyutai/stt-1b-en_fr-mlx"
SENTENCE = (
    "The quick brown fox jumps over the lazy dog. Please book a table for two at seven."
)


def test_constructor_is_cheap():
    asr = KyutaiASR()
    assert asr.model == REPO_1B
    assert asr.latency_ms == 500 and asr.emits_eou
    big = KyutaiASR("kyutai/stt-2.6b-en-mlx")
    assert big.latency_ms == 2500 and not big.emits_eou


def test_worker_events_become_timed_deltas():
    asr = KyutaiASR(timing_offset_ms=-100)
    asr._audio_s = 5.0
    events = [
        {"ev": "text", "s": "Hello", "t0": 0.5, "t1": 0.58},
        {"ev": "text", "s": " ", "t0": 0.66, "t1": 0.74},  # blank: held
        {"ev": "text", "s": "7", "t0": 0.74, "t1": 0.82},
        {"ev": "eou", "p": 0.9},
        {"ev": "text", "s": " ", "t0": 0.9, "t1": 0.98},  # released on flush
    ]
    ups = asr._to_updates(events, final=True)
    text, timings = replay(ups)
    assert text == "Hello 7 "
    assert [t.text for t in timings] == ["Hello", " 7", " "]
    assert timings[0].start == pytest.approx(0.4)
    assert timings[1].start == pytest.approx(0.56)  # the blank's time
    assert any(u.eou for u in ups)
    check_timings([u for u in ups if u.delta.strip()], audio_s=5.0)
    # An older worker without times still yields text, just no timings.
    (u,) = KyutaiASR()._to_updates([{"ev": "text", "s": " hi"}])
    assert u.delta == " hi" and u.timings is None


def test_registry_entry_builds():
    from named_pipes.stt.pipeline import build

    asr = build("asr", "kyutai")
    assert isinstance(asr, KyutaiASR) and asr.model == REPO_1B


def test_mode_resolution(monkeypatch):
    monkeypatch.delenv(K._ENV_PYTHON, raising=False)
    monkeypatch.setattr(K.importlib.util, "find_spec", lambda name: None)
    with pytest.raises(RuntimeError, match="moshi-mlx"):
        KyutaiASR()._resolve_mode()
    assert KyutaiASR(python="/x/python")._resolve_mode() == "worker"
    monkeypatch.setenv(K._ENV_PYTHON, "/y/python")
    asr = KyutaiASR()
    assert asr.python == "/y/python" and asr._resolve_mode() == "worker"


def test_worker_script_is_standalone():
    """The worker must import without named_pipes (it runs under another venv)."""
    with open(K._WORKER) as f:
        src = f.read()
    assert "import named_pipes" not in src and "from named_pipes" not in src
    out = subprocess.run(
        [sys.executable, "-I", K._WORKER, "--help"],
        check=False,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert out.returncode == 0 and "--repo" in out.stdout


def test_worker_reports_load_error():
    """A bad repo id comes back as an ``error`` event, not a hang."""
    if importlib.util.find_spec("mlx") is None:
        pytest.skip("mlx not installed")
    p = subprocess.Popen(
        [sys.executable, "-I", K._WORKER, "--repo", "/nonexistent/repo"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        env={**os.environ, "HF_HUB_OFFLINE": "1"},
    )
    try:
        line = p.stdout.readline()
        assert json.loads(line)["ev"] == "error"
    finally:
        p.stdin.write(b"Q" + struct.pack("<I", 0))
        p.stdin.close()
        p.wait(timeout=30)


def test_load_failure_leaves_no_worker(monkeypatch):
    """KyutaiASR kills and reaps its worker when loading fails."""
    if importlib.util.find_spec("mlx") is None:
        pytest.skip("mlx not installed")
    procs = []
    real_popen = subprocess.Popen

    def spy(*a, **kw):
        procs.append(real_popen(*a, **kw))
        return procs[-1]

    monkeypatch.setattr(K.subprocess, "Popen", spy)
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    asr = KyutaiASR("/nonexistent/repo", python=sys.executable, load_timeout_s=120)
    with pytest.raises(RuntimeError, match="failed to load"):
        asr.load()
    assert asr._proc is None
    assert len(procs) == 1 and procs[0].poll() is not None


def _cached(repo: str) -> bool:
    try:
        from huggingface_hub import try_to_load_from_cache
    except ImportError:
        return False
    return isinstance(try_to_load_from_cache(repo, "model.safetensors"), str)


def _modes() -> list[str]:
    # One mode per session (worker preferred): never hold two 1B models at once.
    if os.environ.get(K._ENV_PYTHON):
        return ["worker"]
    if importlib.util.find_spec("moshi_mlx") is not None:
        return ["inprocess"]
    return ["none"]


@pytest.fixture(scope="module")
def wav_path():
    if shutil.which("say") is None:
        pytest.skip("macOS `say` not available")
    if not _cached(REPO_1B):
        pytest.skip(f"{REPO_1B} not in the Hugging Face cache")
    d = tempfile.mkdtemp()
    path = os.path.join(d, "fox.wav")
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


def _words(text: str) -> set[str]:
    return {w.strip(".,!?").lower() for w in text.split()}


@pytest.mark.parametrize("mode", _modes())
def test_real_streaming_and_eou(mode, wav_path):
    if mode == "none":
        pytest.skip("moshi-mlx not importable and NAMED_PIPES_KYUTAI_PYTHON not set")
    from named_pipes.stt.pipeline.audio_io import load_audio

    audio = load_audio(wav_path)
    tail = np.zeros(16000 * 2, np.float32)
    asr = KyutaiASR(mode=mode)
    asr.load()
    try:
        for _ in range(2):
            asr.reset()
            text, eou = "", 0
            for i in range(0, len(audio), 1280):
                for u in asr.accept(audio[i : i + 1280]):
                    assert u.text is None
                    text += u.delta
                    eou += u.eou
            before_flush = text
            for u in asr.flush():
                text += u.delta
            assert {"quick", "brown", "fox", "lazy"} <= _words(text), text
            assert len(before_flush) < len(text), "flush should drain the delayed tail"
        # With trailing silence the end-of-speech head fires once.
        asr.reset()
        eou = 0
        for chunk in (audio, tail):
            for i in range(0, len(chunk), 1280):
                eou += sum(u.eou for u in asr.accept(chunk[i : i + 1280]))
        if asr.emits_eou:
            assert eou >= 1
    finally:
        proc = asr._proc
        asr.close()
        assert proc is None or proc.poll() is not None, "worker left running"


@pytest.mark.parametrize("mode", _modes())
def test_real_token_timings(mode, wav_path):
    if mode == "none":
        pytest.skip("moshi-mlx not importable and NAMED_PIPES_KYUTAI_PYTHON not set")
    from named_pipes.stt.pipeline.audio_io import load_audio

    audio = load_audio(wav_path)
    asr = KyutaiASR(mode=mode)
    asr.load()
    try:
        asr.reset()
        ups = []
        for i in range(0, len(audio), 1280):
            ups += asr.accept(audio[i : i + 1280])
        ups += asr.flush()
        text, _ = check_timings(ups, len(audio) / 16000)
        assert {"quick", "fox"} <= _words(text)
    finally:
        proc = asr._proc
        asr.close()
        assert proc is None or proc.poll() is not None, "worker left running"


@pytest.mark.parametrize("mode", _modes())
def test_pipeline_run_file(mode, wav_path):
    if mode == "none":
        pytest.skip("moshi-mlx not importable and NAMED_PIPES_KYUTAI_PYTHON not set")
    from named_pipes.stt.pipeline import PipelineConfig, VoicePipeline

    p = VoicePipeline(
        PipelineConfig(
            asr="kyutai", asr_options={"mode": mode}, vad="energy", turn="silence"
        )
    )
    try:
        stats = p.run_file(wav_path, trailing_silence_ms=1200)
    finally:
        p.close()
    assert len(stats["turns"]) == 1
    turn = stats["turns"][0]
    assert {"quick", "fox", "table"} <= _words(turn["text"]), turn["text"]
    assert turn["first_token_ms"] is not None
