"""© 2025–2026, Stefan Webb. Some Rights Reserved.

Except where otherwise noted, this work is licensed under a
Creative Commons Attribution-ShareAlike 4.0 International License
https://creativecommons.org/licenses/by-sa/4.0/deed.en

Component contracts for the realtime voice pipeline.

Every stage of the pipeline is a small object with a ``load()`` step (heavy:
downloads weights, builds graphs) and cheap streaming methods. All audio is
mono float32 PCM at ``SAMPLE_RATE`` (16 kHz); components that need another rate
resample internally.

Threading: the engine calls every component from a single worker thread. MLX
components must not spin up their own Metal work on other threads (concurrent
Metal use from several threads hangs), so do all inference inside the methods
below.

Stages, in signal order::

    mic ─► EchoCanceller ─► Isolator ─┬──────────────────────► StreamingASR ─► text
                                      └─► Denoiser ─► VAD ─► TurnDetector ─► turn end

The echo canceller removes the agent's own voice (what the loudspeaker plays)
before anything else listens. The isolator (target-speaker extraction) feeds both paths because it is the one
kind of enhancement that lowers recognizer WER. The denoiser only feeds the VAD
and turn detector by default, because generic denoising in front of a modern
recognizer usually leaves WER flat or worse (see ``Realtime ASR companion
models.md``).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np

SAMPLE_RATE = 16000


def ms_to_samples(ms: float, sr: int = SAMPLE_RATE) -> int:
    return int(round(ms * sr / 1000.0))


def as_mono_f32(audio) -> np.ndarray:
    a = np.asarray(audio, dtype=np.float32)
    if a.ndim == 2:
        a = a.mean(axis=1) if a.shape[1] <= 8 else a.mean(axis=0)
    return np.ascontiguousarray(a.reshape(-1))


def resample(audio: np.ndarray, sr_in: int, sr_out: int) -> np.ndarray:
    """Band-limited polyphase resample (scipy if present, else linear)."""
    if sr_in == sr_out or len(audio) == 0:
        return audio.astype(np.float32, copy=False)
    try:
        from math import gcd

        from scipy.signal import resample_poly

        g = gcd(sr_in, sr_out)
        return resample_poly(audio, sr_out // g, sr_in // g).astype(np.float32)
    except ImportError:
        n_out = int(round(len(audio) * sr_out / sr_in))
        x_old = np.linspace(0.0, 1.0, num=len(audio), endpoint=False)
        x_new = np.linspace(0.0, 1.0, num=n_out, endpoint=False)
        return np.interp(x_new, x_old, audio).astype(np.float32)


class StreamResampler:
    """Chunk-wise resampler that keeps sample counts exact across calls.

    Linear interpolation with carried state — adequate for feeding 24/48 kHz
    models from a 16 kHz pipeline in realtime. Use :func:`resample` for files.
    """

    def __init__(self, sr_in: int, sr_out: int):
        self.sr_in = sr_in
        self.sr_out = sr_out
        self._pos = 0.0  # fractional read position into the carried buffer
        self._buf = np.zeros(0, dtype=np.float32)

    def reset(self) -> None:
        self._pos = 0.0
        self._buf = np.zeros(0, dtype=np.float32)

    def __call__(self, audio: np.ndarray) -> np.ndarray:
        if self.sr_in == self.sr_out:
            return audio.astype(np.float32, copy=False)
        self._buf = np.concatenate([self._buf, audio.astype(np.float32)])
        step = self.sr_in / self.sr_out
        # Need idx+1 available for interpolation.
        n_out = int(np.floor((len(self._buf) - 1 - self._pos) / step)) + 1
        if n_out <= 0:
            return np.zeros(0, dtype=np.float32)
        idx = self._pos + step * np.arange(n_out)
        lo = np.floor(idx).astype(np.int64)
        frac = (idx - lo).astype(np.float32)
        hi = np.minimum(lo + 1, len(self._buf) - 1)  # frac is 0 when lo is last
        out = self._buf[lo] * (1.0 - frac) + self._buf[hi] * frac
        next_pos = self._pos + step * n_out
        drop = int(np.floor(next_pos))
        self._buf = self._buf[drop:]
        self._pos = next_pos - drop
        return out.astype(np.float32)


class Component(ABC):
    """Common lifecycle for every pipeline stage."""

    #: Registry key, set by the registry when the component is built.
    name: str = ""
    #: Hugging Face id or local path of the weights in use (informational).
    model: str | None = None

    def load(self) -> None:
        """Download/initialise weights. Called once, before streaming."""

    def reset(self) -> None:
        """Drop all streaming state (new session or new utterance)."""

    def close(self) -> None:
        """Release resources."""

    def describe(self) -> dict:
        return {"name": self.name, "model": self.model, "class": type(self).__name__}


# ---------------------------------------------------------------------------
# Streaming ASR
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TokenTiming:
    """One recognizer token (or word) with its time span.

    ``text`` is the token exactly as it appears in the transcript, so that
    concatenating the texts of an utterance's timings reproduces the transcript
    (a word-initial token carries its leading space). ``start`` / ``end`` are
    seconds from the first sample passed to ``accept()`` after ``reset()`` —
    the recognizer's own clock for the utterance, pre-roll included.
    """

    text: str
    start: float
    end: float


@dataclass(frozen=True)
class WordTiming:
    """One word with timestamps in seconds (relative to the audio it came from)."""

    word: str
    start: float
    end: float


def tokens_to_words(tokens: list[TokenTiming]) -> list[WordTiming]:
    """Group transcript-ordered tokens into words.

    A token starts a new word when it begins with whitespace, follows a
    whitespace-only token, or is the first non-blank token. Punctuation-only
    tokens attach to the preceding word.
    Word text is stripped of surrounding whitespace.
    """
    words: list[WordTiming] = []
    cur, start, end = "", 0.0, 0.0
    space = False  # a whitespace-only token marks a boundary for the next one
    for t in tokens:
        piece = t.text
        if not piece.strip():
            space = space or bool(piece)
            continue
        new_word = (space or piece[:1].isspace()) and any(ch.isalnum() for ch in piece)
        space = False
        if cur and new_word:
            words.append(WordTiming(cur.strip(), start, end))
            cur = ""
        if not cur:
            start, end = t.start, t.end
        else:
            end = max(end, t.end)
        cur += piece
    if cur.strip():
        words.append(WordTiming(cur.strip(), start, end))
    return words


@dataclass
class ASRUpdate:
    """One increment of recognizer output.

    Append-only recognizers fill ``delta`` only. Recognizers that revise their
    hypothesis (hold-and-revise, chunked offline models) set ``text`` to the full
    current hypothesis for the utterance; the engine then broadcasts the
    revision and derives a delta when the new text extends the old.
    ``eou`` marks an end-of-utterance signal from the recognizer itself (e.g.
    Parakeet Realtime EOU's ``<EOU>`` token or Voxtral's EOS).

    ``timings`` (recognizers with ``emits_timings=True``) gives per-token time
    spans: for a ``delta`` update, the timings of the tokens in that delta; for
    a ``text`` update, the timings of the whole hypothesis (replacing any
    earlier ones). ``None`` means no timing information in this update.
    """

    delta: str = ""
    text: str | None = None
    eou: bool = False
    timings: list[TokenTiming] | None = None


class StreamingASR(Component):
    """A recognizer that consumes audio incrementally within one utterance.

    Lifecycle per utterance (driven by the engine)::

        reset() ─► accept(chunk)* ─► flush() ─► reset() ─► ...

    ``accept`` must be cheap when it has too little audio to do work: buffer
    internally and return ``[]``. ``flush`` pads/finalises and returns the
    remaining output; the engine calls ``reset`` before the next utterance.
    """

    sample_rate: int = SAMPLE_RATE
    #: True if ``ASRUpdate.eou`` is meaningful for this recognizer.
    emits_eou: bool = False
    #: True if ``ASRUpdate.timings`` is filled (per-token time spans).
    emits_timings: bool = False
    #: Algorithmic latency (lookahead) in ms, informational.
    latency_ms: int | None = None

    @abstractmethod
    def accept(self, audio: np.ndarray) -> list[ASRUpdate]:
        """Consume 16 kHz mono float32 audio; return new output, if any."""

    @abstractmethod
    def flush(self) -> list[ASRUpdate]:
        """End of utterance: finalise and return the remaining output."""

    def describe(self) -> dict:
        d = super().describe()
        d.update(
            emits_eou=self.emits_eou,
            emits_timings=self.emits_timings,
            latency_ms=self.latency_ms,
        )
        return d


# ---------------------------------------------------------------------------
# VAD
# ---------------------------------------------------------------------------


class VAD(Component):
    """Frame-wise voice activity detector.

    The engine slices audio into ``frame_samples`` frames and calls
    :meth:`__call__` once per frame, in order. Return the speech probability in
    ``[0, 1]``. Stateful models keep their recurrent state between calls;
    :meth:`reset` clears it.

    Joint VAD + end-of-turn models (Inworld SAVA) also set
    ``last_turn_prob`` after each call; the ``sava`` turn detector reads it.
    """

    frame_samples: int = 512
    last_turn_prob: float | None = None

    @abstractmethod
    def __call__(self, frame: np.ndarray) -> float: ...

    @property
    def frame_ms(self) -> float:
        return 1000.0 * self.frame_samples / SAMPLE_RATE

    def describe(self) -> dict:
        d = super().describe()
        d.update(frame_ms=self.frame_ms)
        return d


# ---------------------------------------------------------------------------
# End-of-turn detection
# ---------------------------------------------------------------------------


class TurnDetector(Component):
    """Decides whether a pause in speech ends the user's turn.

    The engine feeds every frame of in-turn audio (denoised path) to
    :meth:`observe` — streaming models (turn-1-mini) update their state there;
    windowed models (Smart Turn) can ignore it and use the ``turn_audio`` passed
    to :meth:`predict`, which holds the most recent ``window_s`` seconds of the
    turn.

    When the VAD has reported ``pause_ms`` of silence the engine calls
    :meth:`predict`. Return the probability the turn is complete, or ``None``
    for "no opinion" (the engine then waits for ``max_silence_ms``). If
    ``poll_during_pause`` is true the engine keeps calling ``predict`` on every
    VAD frame of the pause; otherwise only once per pause.

    :meth:`on_asr_update` lets recognizer-integrated endpointing (EOU tokens)
    end the turn immediately: return ``True`` to do so.
    """

    window_s: float = 8.0
    poll_during_pause: bool = False

    def bind(self, *, vad: VAD | None = None, asr: StreamingASR | None = None) -> None:
        """Give the detector access to sibling components (e.g. SAVA's VAD)."""

    def observe(self, audio: np.ndarray) -> None:
        """Consume in-turn audio as it arrives."""

    @abstractmethod
    def predict(self, turn_audio: np.ndarray, text: str) -> float | None: ...

    def on_asr_update(self, update: ASRUpdate, text: str) -> bool:
        return False


# ---------------------------------------------------------------------------
# Enhancement: denoisers and target-speaker isolators
# ---------------------------------------------------------------------------


class Enhancer(Component):
    """Streaming audio-to-audio model (denoiser or voice isolator).

    :meth:`process` must return exactly as many samples as it was given, so the
    raw and enhanced paths stay sample-aligned. Models with an algorithmic delay
    therefore emit that many samples of leading silence; report it as
    ``delay_ms`` so the engine can widen the pre-roll.
    """

    sample_rate: int = SAMPLE_RATE
    delay_ms: float = 0.0

    @abstractmethod
    def process(self, audio: np.ndarray) -> np.ndarray: ...

    def describe(self) -> dict:
        d = super().describe()
        d.update(delay_ms=self.delay_ms)
        return d


class Denoiser(Enhancer):
    """Removes stationary and non-stationary noise. Feeds VAD/turn by default."""


class Isolator(Enhancer):
    """Keeps one target talker and suppresses competing voices.

    Enrollment-from-the-call isolators (VoxLock) learn the target from the first
    seconds of speech; :meth:`reset_speaker` forgets it. :meth:`enroll` accepts
    a clean reference clip where the model supports one.
    """

    def reset_speaker(self) -> None:
        self.reset()

    def enroll(self, audio: np.ndarray) -> None:
        raise NotImplementedError(f"{type(self).__name__} does not support enrollment")


class EchoCanceller(Enhancer):
    """Removes the loudspeaker's echo from the microphone signal.

    Without it the microphone hears the agent's own voice: the VAD opens a
    turn, the recognizer transcribes the agent, and barge-in has to be turned
    off unless the user wears headphones. An echo canceller knows what the
    loudspeaker is playing (the *far-end reference*, e.g. the TTS server's
    playback ring) and subtracts its echo, so only the user is left.

    It runs first in the pipeline, ahead of the isolator, and feeds both the
    recognizer and the VAD path. Same-length contract as every
    :class:`Enhancer`.

    ``capture_time`` is the Unix time at which the first sample of ``audio``
    was captured; the canceller uses it to line the microphone up with the
    reference. ``None`` means "it just arrived".
    """

    @abstractmethod
    def process(
        self, audio: np.ndarray, capture_time: float | None = None
    ) -> np.ndarray: ...

    def stats(self) -> dict:
        """Live measurements (convergence, delay, reference state)."""
        return {}


class BufferedEnhancer(Enhancer):
    """Helper: adapts a fixed-hop frame model to the same-length contract.

    Subclasses implement :meth:`process_block` for exactly ``block_samples``
    input samples (returning the same number) and get arbitrary-length
    :meth:`process` with one block of latency added to ``delay_ms``.
    """

    block_samples: int = 160

    def __init__(self) -> None:
        self._in = np.zeros(0, dtype=np.float32)
        self._out = np.zeros(self.block_samples, dtype=np.float32)

    def reset(self) -> None:
        self._in = np.zeros(0, dtype=np.float32)
        self._out = np.zeros(self.block_samples, dtype=np.float32)

    @abstractmethod
    def process_block(self, block: np.ndarray) -> np.ndarray: ...

    def process(self, audio: np.ndarray) -> np.ndarray:
        self._in = np.concatenate([self._in, audio.astype(np.float32)])
        produced = []
        while len(self._in) >= self.block_samples:
            blk = self._in[: self.block_samples]
            self._in = self._in[self.block_samples :]
            produced.append(np.asarray(self.process_block(blk), dtype=np.float32))
        if produced:
            self._out = np.concatenate([self._out, *produced])
        out = self._out[: len(audio)]
        self._out = self._out[len(audio) :]
        if len(out) < len(audio):  # cannot happen with the initial pad, but be safe
            out = np.concatenate([out, np.zeros(len(audio) - len(out), np.float32)])
        return out


# ---------------------------------------------------------------------------
# Forced alignment
# ---------------------------------------------------------------------------


class Aligner(Component):
    """Forced aligner: (audio, known transcript) → per-word time spans.

    Batch, not streaming: each call aligns one whole segment. The server uses
    one to refine recognizer timings after each turn (``align=True``), and
    ``python -m named_pipes.stt.align`` uses one over files.

    ``align`` returns one ``WordTiming`` per whitespace-separated word of
    ``text``, in order, with the word spelled exactly as in ``text`` (aligners
    that normalise internally — numbers spelled out, romanisation — map their
    output back). Times are seconds relative to the start of ``audio``.
    """

    sample_rate: int = SAMPLE_RATE
    #: Longest segment one call accepts, in seconds (``None``: no limit).
    max_audio_s: float | None = None
    #: Languages the aligner supports (informational, e.g. ``"11"``).
    languages: str | None = None

    @abstractmethod
    def align(self, audio: np.ndarray, text: str) -> list[WordTiming]:
        """Align ``text`` to 16 kHz mono float32 ``audio``."""

    def describe(self) -> dict:
        d = super().describe()
        d.update(max_audio_s=self.max_audio_s, languages=self.languages)
        return d
