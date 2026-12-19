"""
© 2025–2026, Stefan Webb. Some Rights Reserved.

Except where otherwise noted, this work is licensed under a
Creative Commons Attribution-ShareAlike 4.0 International License
https://creativecommons.org/licenses/by-sa/4.0/deed.en

Reading an audio or video file as 16 kHz mono float32.

With ffmpeg installed, ``ffprobe`` picks the audio track and finds when it
starts, and ``ffmpeg`` decodes it straight to a pipe: no temporary file, and
nothing at the original rate is held in Python. Without ffmpeg, what
``soundfile`` can open (WAV, FLAC, Ogg, ...) is read block by block and
resampled; anything else needs ffmpeg.

Times count from the start of the file, as a player shows them: an audio
track that starts after the file does is preceded by that much silence.
"""

import json
import logging
import shutil
import subprocess
import threading
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np

from named_pipes.tools.jobs import JobFailed

log = logging.getLogger(__name__)

__all__ = [
    "SAMPLE_RATE",
    "DecodeError",
    "DecodedAudio",
    "MediaInfo",
    "decode_file",
    "find_ffmpeg",
    "probe",
]

SAMPLE_RATE = 16000
#: Samples read from ffmpeg at a time: 1 s.
BLOCK_SAMPLES = SAMPLE_RATE
#: Seconds of decoded audio between two ``decoding`` progress reports.
PROGRESS_EVERY_S = 2.0
#: Most characters of a tool's stderr put in an error message.
MAX_STDERR = 2000

NEEDS_FFMPEG = (
    "this file format needs ffmpeg, which is not installed; install ffmpeg "
    "(e.g. `brew install ffmpeg` or `apt install ffmpeg`) and try again"
)

#: ``on_progress(done_s, total_s)``.
OnProgress = Callable[[float, float | None], object]


class DecodeError(JobFailed):
    """The file can't be read; the message says why, for the client."""


@dataclass(frozen=True)
class MediaInfo:
    """What decoding a file needs to know before it starts."""

    #: Length of the file in seconds; ``None`` if unknown.
    duration_s: float | None
    #: ffmpeg's index of the audio stream to decode; ``None`` when the file
    #: is read with soundfile.
    stream: int | None = None
    #: Seconds from the start of the file to the start of the audio track.
    offset_s: float = 0.0
    warnings: tuple[str, ...] = ()


@dataclass
class DecodedAudio:
    #: 16 kHz mono float32.
    samples: np.ndarray
    duration_s: float
    warnings: list[str] = field(default_factory=list)


def find_ffmpeg() -> tuple[str, str] | None:
    """The paths of ``ffmpeg`` and ``ffprobe``; ``None`` if either is missing."""
    ffmpeg, ffprobe = shutil.which("ffmpeg"), shutil.which("ffprobe")
    if ffmpeg is None or ffprobe is None:
        return None
    return ffmpeg, ffprobe


def _trimmed(stderr: bytes | str) -> str:
    text = stderr.decode(errors="replace") if isinstance(stderr, bytes) else stderr
    text = text.strip()
    return text if len(text) <= MAX_STDERR else "…" + text[-MAX_STDERR:]


def _seconds(value) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


# ---------------------------------------------------------------------------
# Probing
# ---------------------------------------------------------------------------


def probe(path: str) -> MediaInfo:
    """Find the audio track of *path* and its timing; ``DecodeError`` if none."""
    tools = find_ffmpeg()
    if tools is None:
        return _probe_soundfile(path)
    _, ffprobe = tools
    run = subprocess.run(
        [
            ffprobe,
            "-v",
            "error",
            "-print_format",
            "json",
            "-show_format",
            "-show_streams",
            "-select_streams",
            "a",
            path,
        ],
        capture_output=True,
        check=False,
    )
    if run.returncode != 0:
        raise DecodeError(f"ffprobe could not read the file: {_trimmed(run.stderr)}")
    data = json.loads(run.stdout or b"{}")
    streams = [s for s in data.get("streams", []) if s.get("codec_type") == "audio"]
    if not streams:
        raise DecodeError(f"the file has no audio track: '{path}'")
    fmt = data.get("format", {})
    chosen = next(
        (s for s in streams if s.get("disposition", {}).get("default") == 1),
        streams[0],
    )
    warnings: tuple[str, ...] = ()
    if len(streams) > 1:
        number = streams.index(chosen) + 1
        warnings = (
            (
                f"the file has {len(streams)} audio tracks; only track {number} "
                f"(stream {chosen['index']}) was transcribed"
            ),
        )
    format_start = _seconds(fmt.get("start_time")) or 0.0
    audio_start = _seconds(chosen.get("start_time"))
    offset = max(0.0, audio_start - format_start) if audio_start is not None else 0.0
    return MediaInfo(
        duration_s=_seconds(fmt.get("duration")),
        stream=int(chosen["index"]),
        offset_s=offset,
        warnings=warnings,
    )


def _probe_soundfile(path: str) -> MediaInfo:
    try:
        import soundfile

        info = soundfile.info(path)
    except Exception as exc:
        log.debug("soundfile cannot open %s: %s", path, exc)
        raise DecodeError(NEEDS_FFMPEG) from None
    return MediaInfo(
        duration_s=info.frames / info.samplerate if info.samplerate else None
    )


# ---------------------------------------------------------------------------
# Decoding
# ---------------------------------------------------------------------------


def decode_file(
    path: str,
    cancel_event: threading.Event,
    on_progress: OnProgress,
    info: MediaInfo | None = None,
) -> DecodedAudio | None:
    """Decode *path* to 16 kHz mono; ``None`` if *cancel_event* was set.

    *info* is what :func:`probe` said about the file (probed here if not
    given). ``on_progress`` is called now and then with the seconds decoded.
    """
    if info is None:
        info = probe(path)
    if info.stream is None:
        chunks = _decode_soundfile(path, cancel_event, on_progress, info)
    else:
        chunks = _decode_ffmpeg(path, cancel_event, on_progress, info)
    if chunks is None:
        return None
    lead = round(info.offset_s * SAMPLE_RATE)
    if lead > 0:
        chunks.insert(0, np.zeros(lead, np.float32))
    samples = np.concatenate(chunks) if chunks else np.zeros(0, np.float32)
    duration = len(samples) / SAMPLE_RATE
    on_progress(duration, info.duration_s)
    return DecodedAudio(samples, duration, list(info.warnings))


class _Progress:
    """Calls ``on_progress`` every ``PROGRESS_EVERY_S`` of decoded audio."""

    def __init__(self, on_progress: OnProgress, info: MediaInfo):
        self._on_progress = on_progress
        self._total = info.duration_s
        self._offset = info.offset_s
        self._next = 0.0

    def __call__(self, samples: int) -> None:
        done = self._offset + samples / SAMPLE_RATE
        if done >= self._next:
            self._on_progress(done, self._total)
            self._next = done + PROGRESS_EVERY_S


def _decode_ffmpeg(
    path: str,
    cancel_event: threading.Event,
    on_progress: OnProgress,
    info: MediaInfo,
) -> list[np.ndarray] | None:
    tools = find_ffmpeg()
    if tools is None:
        raise DecodeError(NEEDS_FFMPEG)
    ffmpeg, _ = tools
    # The path is absolute, so it can never be read as an option.
    proc = subprocess.Popen(
        [
            ffmpeg,
            "-nostdin",
            "-v",
            "error",
            "-i",
            path,
            "-map",
            f"0:{info.stream}",
            "-vn",
            "-ac",
            "1",
            "-ar",
            str(SAMPLE_RATE),
            "-f",
            "f32le",
            "-",
        ],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    assert proc.stdout is not None and proc.stderr is not None
    # Read stderr on the side, so a chatty ffmpeg can never fill its pipe and
    # stall while we wait on stdout.
    stderr: list[bytes] = []
    reader = threading.Thread(
        target=lambda: stderr.append(proc.stderr.read()),  # type: ignore[union-attr]
        name="ffmpeg-stderr",
        daemon=True,
    )
    reader.start()
    progress = _Progress(on_progress, info)
    chunks: list[np.ndarray] = []
    total = 0
    block_bytes = BLOCK_SAMPLES * 4
    try:
        progress(0)
        while True:
            if cancel_event.is_set():
                proc.terminate()
                # ffmpeg flushes its output as it stops: with nobody reading,
                # that would block, so the pipe is closed first.
                proc.stdout.close()
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
                return None
            data = proc.stdout.read(block_bytes)
            if not data:
                break
            usable = len(data) - len(data) % 4
            block = np.frombuffer(data[:usable], dtype="<f4").astype(np.float32)
            chunks.append(block)
            total += len(block)
            progress(total)
        returncode = proc.wait()
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()
        reader.join()
        proc.stdout.close()
        proc.stderr.close()
    if returncode != 0:
        raise DecodeError(
            f"ffmpeg could not decode the file: {_trimmed(b''.join(stderr))}"
        )
    return chunks


def _decode_soundfile(
    path: str,
    cancel_event: threading.Event,
    on_progress: OnProgress,
    info: MediaInfo,
) -> list[np.ndarray] | None:
    import soundfile

    from named_pipes.stt.pipeline.base import StreamResampler

    progress = _Progress(on_progress, info)
    chunks: list[np.ndarray] = []
    total = 0
    try:
        sound = soundfile.SoundFile(path)
    except Exception:
        raise DecodeError(NEEDS_FFMPEG) from None
    with sound:
        resample = StreamResampler(sound.samplerate, SAMPLE_RATE)
        progress(0)
        while True:
            if cancel_event.is_set():
                return None
            block = sound.read(sound.samplerate, dtype="float32", always_2d=True)
            if not len(block):
                break
            mono = resample(block.mean(axis=1, dtype=np.float32))
            chunks.append(mono)
            total += len(mono)
            progress(total)
    return chunks
