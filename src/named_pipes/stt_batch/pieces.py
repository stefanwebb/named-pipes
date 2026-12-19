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
"""

from dataclasses import dataclass

import numpy as np

from named_pipes.stt.align.batch import plan_chunks, speech_probs
from named_pipes.stt.pipeline.base import VAD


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
