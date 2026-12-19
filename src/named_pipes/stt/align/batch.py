"""© 2025–2026, Stefan Webb. Some Rights Reserved.

Except where otherwise noted, this work is licensed under a
Creative Commons Attribution-ShareAlike 4.0 International License
https://creativecommons.org/licenses/by-sa/4.0/deed.en
"""

"""Batch forced alignment of whole files, chunked at silences.

Aligners have a per-call limit (Qwen3-ForcedAligner: 300 s), and every
aligner is least accurate at segment edges, so long audio is cut at the
longest silences a VAD finds rather than at fixed times.

Transcript handling:

- **Known transcript, one chunk:** aligned directly.
- **Known transcript, several chunks:** a recognizer transcribes each chunk,
  and the transcript's words are distributed across chunks by sequence
  alignment against the recognizer output; each chunk is then aligned to its
  share of the *known* words. The recognizer only decides where chunks split.
- **No transcript:** each chunk is transcribed and aligned to its own text.

Everything here is component-agnostic: pass any ``Aligner``, ``VAD`` and
``StreamingASR`` (see :mod:`named_pipes.stt.pipeline.registry`).
"""


import difflib
import json
import re
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np

from named_pipes.stt.pipeline.base import (
    SAMPLE_RATE,
    VAD,
    Aligner,
    StreamingASR,
    WordTiming,
)

#: Optional post-alignment step: ``(words, chunk_audio, text) -> words``.
PostProcess = Callable[[list[WordTiming], np.ndarray, str], list[WordTiming]]


@dataclass
class Chunk:
    """One aligned segment of the file (times in seconds from file start)."""

    start: float
    end: float
    text: str
    words: list[WordTiming] = field(default_factory=list)
    error: str | None = None


@dataclass
class AlignResult:
    chunks: list[Chunk]

    @property
    def words(self) -> list[WordTiming]:
        return [w for c in self.chunks for w in c.words]

    @property
    def text(self) -> str:
        return " ".join(c.text for c in self.chunks if c.text)


# ---------------------------------------------------------------------------
# Chunking at silences
# ---------------------------------------------------------------------------


def speech_probs(vad: VAD, audio: np.ndarray) -> np.ndarray:
    """Per-frame speech probabilities (``vad.frame_samples`` per frame)."""
    vad.reset()
    n = vad.frame_samples
    frames = len(audio) // n
    return np.array(
        [float(vad(audio[i * n : (i + 1) * n])) for i in range(frames)], np.float32
    )


def plan_chunks(
    audio: np.ndarray,
    max_s: float,
    vad: VAD | None = None,
    *,
    threshold: float = 0.5,
    min_silence_ms: int = 200,
) -> list[tuple[int, int]]:
    """Split ``audio`` into ``(start, end)`` sample spans no longer than ``max_s``.

    Cuts go in the middle of the longest silence (VAD probability below
    ``threshold`` for at least ``min_silence_ms``) in the second half of each
    window, falling back to the longest silence anywhere in the window, then
    to a hard cut. Without a VAD, audio longer than ``max_s`` raises.
    """
    n = len(audio)
    max_len = int(max_s * SAMPLE_RATE)
    if n <= max_len:
        return [(0, n)]
    if vad is None:
        raise ValueError(
            f"audio is {n / SAMPLE_RATE:.0f} s, over the {max_s:.0f} s limit; "
            "a VAD is needed to cut it at silences"
        )
    probs = speech_probs(vad, audio)
    hop = vad.frame_samples
    min_frames = max(1, round(min_silence_ms / (1000 * hop / SAMPLE_RATE)))
    # Silence runs as (centre_sample, length_frames).
    runs: list[tuple[int, int]] = []
    i = 0
    while i < len(probs):
        if probs[i] < threshold:
            j = i
            while j < len(probs) and probs[j] < threshold:
                j += 1
            if j - i >= min_frames:
                runs.append((((i + j) // 2) * hop, j - i))
            i = j
        else:
            i += 1

    spans = []
    cur = 0
    while n - cur > max_len:
        lo, hi = cur + max_len // 2, cur + max_len
        late = [r for r in runs if lo <= r[0] < hi]
        anywhere = [r for r in runs if cur < r[0] < hi]
        pick = max(late or anywhere, key=lambda r: r[1], default=None)
        cut = pick[0] if pick else hi
        spans.append((cur, cut))
        cur = cut
    spans.append((cur, n))
    return spans


# ---------------------------------------------------------------------------
# Transcripts
# ---------------------------------------------------------------------------


def transcribe(asr: StreamingASR, audio: np.ndarray, chunk_ms: int = 80) -> str:
    """Run a streaming recognizer over one segment and return its text."""
    asr.reset()
    text = ""

    def apply(updates):
        nonlocal text
        for u in updates or ():
            if u.text is not None:
                text = u.text
            elif u.delta:
                text += u.delta

    step = int(SAMPLE_RATE * chunk_ms / 1000)
    for i in range(0, len(audio), step):
        apply(asr.accept(audio[i : i + step]))
    apply(asr.flush())
    asr.reset()
    return text.strip()


_NORM = re.compile(r"[^\w']+", re.UNICODE)


def _norm(word: str) -> str:
    return _NORM.sub("", word.lower())


def distribute_words(reference: str, chunk_hyps: list[str]) -> list[str]:
    """Split ``reference`` into one text per chunk, guided by recognizer output.

    Reference words matched (by sequence alignment on normalised words) to a
    hypothesis word inherit that word's chunk. Words the recognizer heard
    differently (a ``replace`` run, e.g. "Could" heard as "Put") take the
    chunks of the hypothesis words they replace, spread proportionally; words
    it missed entirely follow the preceding match. Assignment is kept
    monotonic.
    """
    ref = reference.split()
    if len(chunk_hyps) <= 1:
        return [" ".join(ref)]
    hyp_norm, hyp_chunk = [], []
    for k, h in enumerate(chunk_hyps):
        for w in h.split():
            hyp_norm.append(_norm(w))
            hyp_chunk.append(k)
    ref_norm = [_norm(w) for w in ref]
    assign: list[int | None] = [None] * len(ref)
    sm = difflib.SequenceMatcher(None, ref_norm, hyp_norm, autojunk=False)
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "equal":
            for d in range(i2 - i1):
                assign[i1 + d] = hyp_chunk[j1 + d]
        elif tag == "replace":
            n_ref, n_hyp = i2 - i1, j2 - j1
            for d in range(n_ref):
                assign[i1 + d] = hyp_chunk[j1 + d * n_hyp // n_ref]
    out: list[list[str]] = [[] for _ in chunk_hyps]
    cur = 0
    for w, k in zip(ref, assign, strict=True):
        if k is not None:
            cur = max(cur, k)
        out[cur].append(w)
    return [" ".join(ws) for ws in out]


# ---------------------------------------------------------------------------
# Alignment
# ---------------------------------------------------------------------------


def align_audio(
    audio: np.ndarray,
    aligner: Aligner,
    text: str | None = None,
    *,
    asr: StreamingASR | None = None,
    vad: VAD | None = None,
    max_chunk_s: float | None = None,
    postprocess: PostProcess | None = None,
) -> AlignResult:
    """Align 16 kHz mono ``audio`` (see the module docstring for the strategy)."""
    limit = max_chunk_s or aligner.max_audio_s or float("inf")
    spans = plan_chunks(audio, limit, vad) if np.isfinite(limit) else [(0, len(audio))]

    if text is None or len(spans) > 1:
        if asr is None:
            why = (
                "no transcript was given"
                if text is None
                else f"the audio needs {len(spans)} chunks"
            )
            raise ValueError(f"a recognizer (--asr) is needed because {why}")
        hyps = [transcribe(asr, audio[s:e]) for s, e in spans]
        texts = hyps if text is None else distribute_words(text, hyps)
    else:
        texts = [" ".join(text.split())]

    chunks = []
    for (s, e), t in zip(spans, texts, strict=True):
        c = Chunk(s / SAMPLE_RATE, e / SAMPLE_RATE, t)
        if t:
            seg = audio[s:e]
            try:
                words = aligner.align(seg, t)
                if postprocess is not None:
                    words = postprocess(words, seg, t)
                c.words = [
                    WordTiming(w.word, w.start + c.start, w.end + c.start)
                    for w in words
                ]
            except Exception as exc:  # one bad chunk shouldn't sink the file
                c.error = f"{type(exc).__name__}: {exc}"
        chunks.append(c)
    return AlignResult(chunks)


# ---------------------------------------------------------------------------
# Output formats
# ---------------------------------------------------------------------------


def _ts(t: float, sep: str) -> str:
    ms = round(t * 1000)
    h, ms = divmod(ms, 3_600_000)
    m, ms = divmod(ms, 60_000)
    s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d}{sep}{ms:03d}"


def cues(
    words: list[WordTiming],
    max_chars: int = 42,
    max_s: float = 5.0,
    max_gap_s: float = 0.8,
    *,
    speakers: list[str | None] | None = None,
) -> list[tuple[float, float, str]]:
    """Group words into subtitle cues, breaking at sentence ends, long gaps,
    ``max_chars`` and ``max_s``.

    With ``speakers`` (one per word), a cue also breaks where the speaker
    changes.
    """
    if speakers is not None and len(speakers) != len(words):
        raise ValueError(f"speakers has {len(speakers)} entries for {len(words)} words")
    out: list[tuple[float, float, str]] = []
    cur: list[WordTiming] = []
    for i, w in enumerate(words):
        if cur:
            text = " ".join(x.word for x in cur)
            if (
                len(text) + 1 + len(w.word) > max_chars
                or w.end - cur[0].start > max_s
                or w.start - cur[-1].end > max_gap_s
                or cur[-1].word[-1:] in ".?!"
                or (speakers is not None and speakers[i] != speakers[i - 1])
            ):
                out.append((cur[0].start, cur[-1].end, text))
                cur = []
        cur.append(w)
    if cur:
        out.append((cur[0].start, cur[-1].end, " ".join(x.word for x in cur)))
    return out


def subtitles(cue_list: list[tuple[float, float, str]], fmt: str) -> str:
    """Render *cue_list* as ``srt`` (numbered blocks) or ``vtt``."""
    if fmt not in ("srt", "vtt"):
        raise ValueError(f"unknown subtitle format {fmt!r}; use srt or vtt")
    lines = ["WEBVTT", ""] if fmt == "vtt" else []
    sep = "." if fmt == "vtt" else ","
    for i, (a, b, text) in enumerate(cue_list, 1):
        if fmt == "srt":
            lines.append(str(i))
        lines += [f"{_ts(a, sep)} --> {_ts(b, sep)}", text, ""]
    return "\n".join(lines)


def format_result(result: AlignResult, fmt: str, file_id: str = "audio") -> str:
    """Render as ``json``, ``srt``, ``vtt``, ``ctm`` or ``tsv``."""
    words = result.words
    if fmt == "json":
        return json.dumps(
            {
                "text": result.text,
                "words": [
                    {"word": w.word, "start": round(w.start, 3), "end": round(w.end, 3)}
                    for w in words
                ],
                "chunks": [
                    {
                        "start": round(c.start, 3),
                        "end": round(c.end, 3),
                        "text": c.text,
                        **({"error": c.error} if c.error else {}),
                    }
                    for c in result.chunks
                ],
            },
            ensure_ascii=False,
            indent=2,
        )
    if fmt == "tsv":
        return "".join(f"{w.start:.3f}\t{w.end:.3f}\t{w.word}\n" for w in words)
    if fmt == "ctm":
        return "".join(
            f"{file_id} 1 {w.start:.3f} {w.end - w.start:.3f} {w.word}\n" for w in words
        )
    if fmt in ("srt", "vtt"):
        return subtitles(cues(words), fmt)
    raise ValueError(f"unknown format {fmt!r}; use json, srt, vtt, ctm or tsv")
