"""
© 2025–2026, Stefan Webb. Some Rights Reserved.

Except where otherwise noted, this work is licensed under a
Creative Commons Attribution-ShareAlike 4.0 International License
https://creativecommons.org/licenses/by-sa/4.0/deed.en

Tests for reading the input of an stt-batch job: video and audio through
ffmpeg (files generated here; skipped without ffmpeg), keeping a late audio
track's start, several audio tracks, no audio track, cancelling ffmpeg, and
the soundfile fallback when ffmpeg is missing.
"""

import itertools
import os
import subprocess
import threading

import numpy as np
import pytest

from named_pipes.stt_batch import STTBatchConfig, STTBatchServer, decode
from named_pipes.stt_batch.decode import DecodeError, decode_file, find_ffmpeg
from named_pipes.tools.client import ToolClient

sf = pytest.importorskip("soundfile")

_names = itertools.count()
TOOLS = find_ffmpeg()
needs_ffmpeg = pytest.mark.skipif(TOOLS is None, reason="ffmpeg is not installed")


def ffmpeg(*args: str) -> None:
    assert TOOLS is not None
    subprocess.run([TOOLS[0], "-y", "-v", "error", *args], check=True)


def tone(seconds: float, freq: int = 440) -> list[str]:
    return ["-f", "lavfi", "-i", f"sine=frequency={freq}:duration={seconds}"]


def video(seconds: float) -> list[str]:
    return ["-f", "lavfi", "-i", f"color=c=black:s=64x64:d={seconds}"]


def _decode(path: str) -> decode.DecodedAudio:
    audio = decode_file(path, threading.Event(), lambda done, total: None)
    assert audio is not None
    return audio


@pytest.fixture
def stt_batch(tmp_path, monkeypatch):
    pipes = tmp_path / "pipes"
    pipes.mkdir()
    monkeypatch.setenv("NAMED_PIPES_DIR", str(pipes))
    config = STTBatchConfig(
        name=f"t{os.getpid()}sttbdec{next(_names)}", backend="stub", verbose=False
    )
    server = STTBatchServer(config)
    server.listen()
    assert server.wait_until_ready(5)
    yield server
    server.close()


def _run(server: STTBatchServer, path: str) -> dict:
    """Run a job on *path* to its end; its last event."""
    done = threading.Event()
    end: dict = {}

    def on_event(msg: dict) -> None:
        if msg["event"] in ("job_done", "error") and "job_id" in msg:
            end.update(msg)
            done.set()

    with ToolClient(server.name) as client:
        client.on_any(on_event)
        reply = client.request("transcribe", path=path)
        assert reply["event"] == "job_queued", reply
        assert done.wait(20)
    return end


# ---------------------------------------------------------------------------
# With ffmpeg
# ---------------------------------------------------------------------------


@needs_ffmpeg
def test_an_mp4_with_a_tone_is_transcribed(stt_batch, tmp_path):
    path = str(tmp_path / "tone.mp4")
    ffmpeg(*video(2), *tone(2), "-c:v", "mpeg4", "-c:a", "aac", path)
    end = _run(stt_batch, path)
    assert end["event"] == "job_done", end
    assert end["result"]["duration_s"] == pytest.approx(2.0, abs=0.1)
    assert end["result"]["warnings"] == []


@needs_ffmpeg
def test_a_late_audio_track_keeps_its_start(tmp_path):
    path = str(tmp_path / "late.mp4")
    ffmpeg(
        *video(3),
        "-itsoffset",
        "1",
        *tone(2),
        "-map",
        "0:v",
        "-map",
        "1:a",
        "-c:v",
        "mpeg4",
        "-c:a",
        "aac",
        path,
    )
    info = decode.probe(path)
    audio = _decode(path)
    samples = audio.samples
    assert samples.dtype == np.float32
    assert np.abs(samples[: int(0.95 * 16000)]).max() < 1e-3
    assert np.abs(samples[int(1.1 * 16000) : int(1.5 * 16000)]).max() > 0.1
    assert info.duration_s is not None
    assert abs(len(samples) / 16000 - info.duration_s) < 0.1


@needs_ffmpeg
def test_two_audio_tracks_give_a_warning(stt_batch, tmp_path):
    path = str(tmp_path / "two.mp4")
    ffmpeg(
        *tone(1, 440),
        *tone(1, 880),
        "-map",
        "0:a",
        "-map",
        "1:a",
        "-c:a",
        "aac",
        path,
    )
    end = _run(stt_batch, path)
    assert end["event"] == "job_done", end
    assert len(end["result"]["warnings"]) == 1
    assert "2 audio tracks" in end["result"]["warnings"][0]


@needs_ffmpeg
def test_a_video_without_audio_fails(stt_batch, tmp_path):
    path = str(tmp_path / "silent.mp4")
    ffmpeg(*video(1), "-c:v", "mpeg4", path)
    end = _run(stt_batch, path)
    assert end["event"] == "error"
    assert "no audio track" in end["message"]
    assert "segment" not in end


@needs_ffmpeg
def test_an_ffprobe_failure_fails_with_its_message(tmp_path):
    path = tmp_path / "junk.mp4"
    path.write_bytes(b"not a video")
    with pytest.raises(DecodeError, match="ffprobe"):
        decode.probe(str(path))


@needs_ffmpeg
def test_cancelling_terminates_ffmpeg(tmp_path, monkeypatch):
    path = str(tmp_path / "long.wav")
    ffmpeg(*tone(120), path)
    procs: list[subprocess.Popen] = []
    popen = subprocess.Popen

    def recording_popen(*args, **kwargs):
        assert "shell" not in kwargs
        proc = popen(*args, **kwargs)
        procs.append(proc)
        return proc

    monkeypatch.setattr(decode.subprocess, "Popen", recording_popen)
    cancel = threading.Event()
    reports: list[float] = []

    def on_progress(done: float, total: float | None) -> None:
        reports.append(done)
        if done > 0:
            cancel.set()

    assert decode_file(path, cancel, on_progress) is None
    decoders = [p for p in procs if p.args[0] == TOOLS[0]]
    assert len(decoders) == 1
    assert decoders[0].returncode is not None  # it has exited
    assert decoders[0].returncode != 0
    assert max(reports) < 120
    assert sorted(os.listdir(tmp_path)) == ["long.wav"]


@needs_ffmpeg
def test_decoding_reports_progress_with_the_probed_total(tmp_path):
    path = str(tmp_path / "ten.wav")
    ffmpeg(*tone(10), path)
    reports: list[tuple[float, float | None]] = []
    audio = decode_file(path, threading.Event(), lambda d, t: reports.append((d, t)))
    assert audio is not None
    assert len(reports) >= 5
    assert [t for _, t in reports] == [pytest.approx(10.0, abs=0.05)] * len(reports)
    assert reports[-1][0] == pytest.approx(10.0, abs=0.05)


# ---------------------------------------------------------------------------
# Without ffmpeg
# ---------------------------------------------------------------------------


def test_without_ffmpeg_a_wav_is_read_with_soundfile(tmp_path, monkeypatch):
    monkeypatch.setattr(decode, "find_ffmpeg", lambda: None)
    path = str(tmp_path / "stereo.wav")
    t = np.arange(int(2.5 * 44100)) / 44100
    left = 0.5 * np.sin(2 * np.pi * 440 * t)
    sf.write(path, np.stack([left, -left * 0.0 + 0.2], axis=1), 44100)
    audio = _decode(path)
    assert audio.samples.ndim == 1
    assert audio.samples.dtype == np.float32
    assert abs(len(audio.samples) - int(2.5 * 16000)) <= 2
    assert audio.duration_s == pytest.approx(2.5, abs=1e-3)
    # The mean of the two channels: a 0.1 offset under a 0.25 tone.
    assert audio.samples.mean() == pytest.approx(0.1, abs=0.01)
    assert np.abs(audio.samples).max() == pytest.approx(0.35, abs=0.01)


def test_without_ffmpeg_other_files_need_it(tmp_path, monkeypatch):
    monkeypatch.setattr(decode, "find_ffmpeg", lambda: None)
    path = tmp_path / "clip.mp4"
    path.write_bytes(b"\x00\x00\x00\x18ftypmp42")
    with pytest.raises(DecodeError, match="ffmpeg") as err:
        _decode(str(path))
    assert "brew install ffmpeg" in str(err.value)


def test_without_ffmpeg_the_job_fails_with_the_hint(stt_batch, tmp_path, monkeypatch):
    monkeypatch.setattr(decode, "find_ffmpeg", lambda: None)
    path = tmp_path / "clip.mp4"
    path.write_bytes(b"\x00\x00\x00\x18ftypmp42")
    end = _run(stt_batch, str(path))
    assert end["event"] == "error"
    assert "ffmpeg" in end["message"]


def test_without_ffmpeg_cancelling_stops_reading(tmp_path, monkeypatch):
    monkeypatch.setattr(decode, "find_ffmpeg", lambda: None)
    path = str(tmp_path / "long.wav")
    sf.write(path, np.zeros(60 * 8000, np.float32), 8000)
    cancel = threading.Event()
    reports: list[float] = []

    def on_progress(done: float, total: float | None) -> None:
        reports.append(done)
        if done > 0:
            cancel.set()

    assert decode_file(path, cancel, on_progress) is None
    assert max(reports) < 60
