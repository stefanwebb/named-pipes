"""
© 2025–2026, Stefan Webb. Some Rights Reserved.

Except where otherwise noted, this work is licensed under a
Creative Commons Attribution-ShareAlike 4.0 International License
https://creativecommons.org/licenses/by-sa/4.0/deed.en

Cutting a file into pieces at silences, for any ``stt-batch`` backend whose
model has a length limit.

The VAD runs over the whole file once. Its probabilities decide both where
:func:`named_pipes.stt.align.batch.plan_chunks` cuts and which pieces hold
speech, so a backend can skip the silent ones without a second pass.

:func:`speech_spans` turns the same probabilities into the stretches of
speech themselves, for ``detect_speech``.
"""

from dataclasses import dataclass

import numpy as np

from named_pipes.stt.align.batch import plan_chunks, speech_probs
from named_pipes.stt.pipeline.base import SAMPLE_RATE, VAD


@dataclass(frozen=True)
class Piece:
    #: Sample indices into the file: ``[start, end)``.
    start: int
    end: int
    #: Whether a VAD frame in the piece reached the threshold.
    speech: bool


class _ReplayVAD(VAD):
    """Replays probabilities computed earlier, one per call."""

    def __init__(self, frame_samples: int, probs: np.ndarray):
        self.frame_samples = frame_samples
        self._probs = probs
        self._i = 0

    def reset(self) -> None:
        self._i = 0

    def __call__(self, frame: np.ndarray) -> float:
        prob = float(self._probs[self._i])
        self._i += 1
        return prob


def plan_pieces(
    audio: np.ndarray,
    vad: VAD,
    max_s: float,
    *,
    threshold: float = 0.5,
    min_silence_ms: int = 200,
) -> list[Piece]:
    """Cut *audio* (16 kHz mono) into pieces no longer than *max_s*.

    The pieces cover the file without gaps: cuts go in silences, as
    :func:`~named_pipes.stt.align.batch.plan_chunks` places them. A piece has
    ``speech`` if any VAD frame wholly or partly inside it has a probability
    of at least *threshold*.
    """
    if len(audio) == 0:
        return []
    probs = speech_probs(vad, audio)
    hop = vad.frame_samples
    spans = plan_chunks(
        audio,
        max_s,
        _ReplayVAD(hop, probs),
        threshold=threshold,
        min_silence_ms=min_silence_ms,
    )
    pieces = []
    for start, end in spans:
        frames = probs[start // hop : -(-end // hop)]
        pieces.append(Piece(start, end, bool((frames >= threshold).any())))
    return pieces


def speech_spans(
    probs: np.ndarray,
    frame_samples: int,
    n_samples: int,
    *,
    threshold: float = 0.5,
    min_silence_ms: float = 300,
    min_speech_ms: float = 100,
    pad_ms: float = 100,
) -> list[tuple[int, int]]:
    """The stretches of speech in VAD *probs*, as sample indices ``[start, end)``.

    Speech is a run of frames of at least *threshold*. Runs less than
    *min_silence_ms* apart are one stretch; a stretch then shorter than
    *min_speech_ms* is dropped. Each is widened by *pad_ms* at both ends,
    but never past the file or the middle of the silence next to it, so
    stretches are in order and never overlap.
    """

    def samples(ms: float) -> int:
        return round(ms * SAMPLE_RATE / 1000)

    edges = np.diff(np.concatenate([[False], probs >= threshold, [False]]).astype(int))
    runs: list[list[int]] = []
    for start, end in zip(
        np.flatnonzero(edges == 1).tolist(),
        np.flatnonzero(edges == -1).tolist(),
        strict=True,
    ):
        start, end = start * frame_samples, min(end * frame_samples, n_samples)
        if runs and start - runs[-1][1] < samples(min_silence_ms):
            runs[-1][1] = end
        else:
            runs.append([start, end])
    runs = [run for run in runs if run[1] - run[0] >= samples(min_speech_ms)]

    pad = samples(pad_ms)
    spans = []
    for i, (start, end) in enumerate(runs):
        lo = (runs[i - 1][1] + start) // 2 if i else 0
        hi = (end + runs[i + 1][0]) // 2 if i + 1 < len(runs) else n_samples
        spans.append((max(start - pad, lo), min(end + pad, hi)))
    return spans
