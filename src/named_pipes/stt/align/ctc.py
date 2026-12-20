"""© 2025–2026, Stefan Webb. Some Rights Reserved.

Except where otherwise noted, this work is licensed under a
Creative Commons Attribution-ShareAlike 4.0 International License
https://creativecommons.org/licenses/by-sa/4.0/deed.en
"""

"""CTC forced alignment: any Hugging Face wav2vec2-style CTC model + Viterbi.

Emissions come from a ``transformers`` CTC model on the CPU (20 ms frames);
the best monotonic path through the known transcript is found by the
memory-efficient C++ Viterbi from the ``ctc-forced-aligner`` package when it
is installed (PyPI 1.0.x, Deskpai licence: attribution required when
redistributing), else by an equivalent NumPy Viterbi (~5x slower: about 1 s
for 300 s of audio). This replaces torchaudio's deprecated ``forced_align``.
Only the package's Viterbi kernel is used: its own ONNX path is hard-wired to
one MMS export and its text pipeline to the MMS vocabulary.

Registry entries:

- ``ctc-en``: ``facebook/wav2vec2-base-960h`` (English, Apache-2.0).
- ``mms``: ``MahmoudAshraf/mms-300m-1130-forced-aligner`` (1,130 languages
  via uroman romanisation; CC-BY-NC-4.0, non-commercial).

The transcript is normalised per word (numbers spelled out, punctuation
stripped, optional romanisation) and every output timing maps back to the
input word it came from. ``star`` inserts a wildcard token that absorbs
speech missing from the transcript, for text that is not verbatim.
"""


import unicodedata

import numpy as np

from named_pipes import models
from named_pipes.stt.align import postprocess as pp
from named_pipes.stt.pipeline.base import SAMPLE_RATE, Aligner, WordTiming

DEFAULT_MODEL = "facebook/wav2vec2-base-960h"

#: Signed offsets ``(start_ms, end_ms)`` added to the raw frame times, per
#: model. CTC posteriors are peaky: a word's first letter fires after its
#: acoustic onset and its last letter well before the word dies away.
#: Measured on synthetic clips with sample-exact word labels; median errors
#: were stable from clean to 0 dB SNR: wav2vec2-base-960h +40 ms start /
#: -111 ms end, MMS-FA +25 ms / -92 ms. Ends never move past the next word's
#: start.
DEFAULT_OFFSETS: dict[str, tuple[float, float]] = {
    "facebook/wav2vec2-base-960h": (-40.0, 100.0),
    "MahmoudAshraf/mms-300m-1130-forced-aligner": (-25.0, 90.0),
}

_STAR_MODES = ("none", "edges", "segment")


# ---------------------------------------------------------------------------
# Viterbi
# ---------------------------------------------------------------------------


def viterbi_numpy(log_probs: np.ndarray, targets: np.ndarray, blank: int) -> np.ndarray:
    """Best CTC path; returns the target index per frame (-1 for blank).

    ``log_probs`` is ``(T, C)``; ``targets`` is ``(L,)`` without blanks.
    Raises ``ValueError`` if the audio is too short for the targets.
    """
    T = log_probs.shape[0]
    L = len(targets)
    S = 2 * L + 1
    ext = np.full(S, blank, dtype=np.int64)
    ext[1::2] = targets
    skip = np.zeros(S, bool)  # s may come from s-2
    skip[3::2] = targets[1:] != targets[:-1]
    neg = np.float32(-np.inf)
    alpha = np.full(S, neg, np.float32)
    alpha[0] = log_probs[0, blank]
    if S > 1:
        alpha[1] = log_probs[0, ext[1]]
    back = np.zeros((T, S), np.int8)
    for t in range(1, T):
        stay = alpha
        one = np.concatenate([[neg], alpha[:-1]])
        two = np.where(skip, np.concatenate([[neg, neg], alpha[:-2]]), neg)
        stack = np.stack([stay, one, two])
        choice = np.argmax(stack, axis=0)
        alpha = stack[choice, np.arange(S)] + log_probs[t, ext]
        back[t] = choice
    ends = [S - 1] + ([S - 2] if S > 1 else [])
    s = max(ends, key=lambda k: alpha[k])
    if not np.isfinite(alpha[s]):
        raise ValueError(f"audio too short to align {L} tokens in {T} frames")
    path = np.empty(T, np.int64)
    for t in range(T - 1, -1, -1):
        path[t] = s
        s -= int(back[t, s])
    return np.where(path % 2 == 1, (path - 1) // 2, -1)


def _viterbi_package(log_probs: np.ndarray, targets: np.ndarray, blank: int):
    """Target index per frame via ``ctc-forced-aligner``'s C++ kernel."""
    from ctc_forced_aligner.ctc_aligner import align_sequences

    if len(targets) > log_probs.shape[0]:
        raise ValueError(
            f"audio too short to align {len(targets)} tokens in {log_probs.shape[0]} frames"
        )
    paths, _ = align_sequences(log_probs[None].astype(np.float32), targets[None], blank)
    labels = paths[0]
    # Labels → target indices: a new target starts at every non-blank frame
    # whose label differs from the previous frame's (CTC needs a blank
    # between two equal consecutive targets).
    out = np.full(len(labels), -1, np.int64)
    j, prev = -1, blank
    for t, lab in enumerate(labels):
        if lab != blank:
            if lab != prev:
                j += 1
            if j >= len(targets) or targets[j] != lab:
                raise ValueError("Viterbi path does not follow the targets")
            out[t] = j
        prev = lab
    if j != len(targets) - 1:
        raise ValueError("Viterbi path does not cover every target")
    return out


def viterbi(log_probs: np.ndarray, targets: np.ndarray, blank: int) -> np.ndarray:
    """C++ kernel when ``ctc-forced-aligner`` is installed, else NumPy."""
    try:
        return _viterbi_package(log_probs, targets, blank)
    except ImportError:
        return viterbi_numpy(log_probs, targets, blank)


def target_spans(path: np.ndarray, n_targets: int) -> list[tuple[int, int] | None]:
    """``(first_frame, last_frame)`` per target index from a Viterbi path."""
    spans: list[tuple[int, int] | None] = [None] * n_targets
    for t in np.flatnonzero(path >= 0):
        j = int(path[t])
        cur = spans[j]
        spans[j] = (int(t), int(t)) if cur is None else (cur[0], int(t))
    return spans


# ---------------------------------------------------------------------------
# Aligner
# ---------------------------------------------------------------------------


class CTCAligner(Aligner):
    """Forced aligner over a wav2vec2-style CTC model (``transformers``, CPU).

    Options:
        language: ISO code or name, for number spelling and uroman
            (default ``"en"``).
        romanize: transliterate to Latin script with uroman before aligning
            (MMS; the registry's ``mms`` entry sets it).
        normalize: spell out numbers and symbols (default True). Punctuation
            is always stripped; characters outside the model's vocabulary
            are dropped.
        star: wildcard token for non-verbatim transcripts — ``"none"``
            (default), ``"edges"`` (unscripted speech before/after the text)
            or ``"segment"`` (also between every pair of words, as
            ctc-forced-aligner does). Each costs a little accuracy on
            verbatim text.
        repair: outlier repair (default True).
        offset_ms / end_offset_ms: signed calibration added to starts / ends
            (default: the per-model value in :data:`DEFAULT_OFFSETS`).
        window_s / context_s: emissions are computed in windows of
            ``window_s`` with ``context_s`` of overlap on each side, so memory
            stays flat on long files.
        device: torch device (default ``"cpu"``; keeps Metal free for MLX).
    """

    max_audio_s = None
    languages = "per model"

    def __init__(
        self,
        model: str | None = None,
        *,
        language: str = "en",
        romanize: bool = False,
        normalize: bool = True,
        star: str = "none",
        repair: bool = True,
        offset_ms: float | None = None,
        end_offset_ms: float | None = None,
        window_s: float = 30.0,
        context_s: float = 2.0,
        device: str = "cpu",
        **_options,
    ):
        if star not in _STAR_MODES:
            raise ValueError(f"star must be one of {_STAR_MODES}, not {star!r}")
        self.model = model or DEFAULT_MODEL
        self.language = language
        self.romanize = romanize
        self.normalize = normalize
        self.star = star
        self.repair = repair
        default = DEFAULT_OFFSETS.get(self.model, (0.0, 0.0))
        self.offset_ms = default[0] if offset_ms is None else float(offset_ms)
        if end_offset_ms is not None:
            self.end_offset_ms = float(end_offset_ms)
        else:
            self.end_offset_ms = default[1] if offset_ms is None else self.offset_ms
        self.window_s = window_s
        self.context_s = context_s
        self.device = device
        self.languages = "1,130 (uroman)" if romanize else "per model"
        #: Indices of the words the last ``align`` call repaired.
        self.last_repaired: list[int] = []
        self._net = None
        self._vocab: dict[str, int] = {}
        self._blank = 0
        self._delim: int | None = None
        self._upper = False
        self._do_normalize = True
        self._hop = 320

    # -- loading --------------------------------------------------------------

    def load(self) -> None:
        if self._net is not None:
            return
        import torch
        from transformers.utils import logging as hf_logging

        self._torch = torch
        # Quiet the unused-weight report and progress bar printed on every load.
        verbosity = hf_logging.get_verbosity()
        bar = hf_logging.is_progress_bar_enabled()
        hf_logging.set_verbosity_error()
        hf_logging.disable_progress_bar()
        try:
            self._load_model()
        finally:
            hf_logging.set_verbosity(verbosity)
            if bar:
                hf_logging.enable_progress_bar()

    def _load_model(self) -> None:
        from transformers import (
            AutoConfig,
            AutoFeatureExtractor,
            AutoModelForCTC,
            AutoTokenizer,
        )

        pin = models.pin(self.model)  # the registry's revision, if it lists the model
        config = AutoConfig.from_pretrained(self.model, **pin)
        tok = AutoTokenizer.from_pretrained(self.model, **pin)
        try:
            fe = AutoFeatureExtractor.from_pretrained(self.model, **pin)
            self._do_normalize = bool(getattr(fe, "do_normalize", True))
        except Exception:
            self._do_normalize = True
        vocab = tok.get_vocab()
        if vocab and isinstance(next(iter(vocab.values())), dict):  # per-language
            vocab = next(iter(vocab.values()))
        self._vocab = dict(vocab)
        if "<blank>" in vocab:
            self._blank = vocab["<blank>"]
        elif tok.pad_token_id is not None:
            self._blank = int(tok.pad_token_id)
        else:
            self._blank = int(getattr(config, "pad_token_id", 0) or 0)
        delim = getattr(tok, "word_delimiter_token", None)
        self._delim = vocab.get(delim) if delim else None
        letters = [k for k in vocab if len(k) == 1 and k.isalpha()]
        self._upper = bool(letters) and all(k.isupper() for k in letters)
        self._hop = int(np.prod(getattr(config, "conv_stride", [320])))
        net = AutoModelForCTC.from_pretrained(self.model, **pin)
        net.eval()
        self._net = net.to(self.device)

    def close(self) -> None:
        self._net = None

    # -- emissions ------------------------------------------------------------

    def _logits(self, x: np.ndarray) -> np.ndarray:
        torch = self._torch
        with torch.inference_mode():
            inp = torch.from_numpy(np.ascontiguousarray(x, np.float32))[None]
            out = self._net(inp.to(self.device)).logits[0]
            return torch.log_softmax(out.float(), dim=-1).cpu().numpy()

    def emissions(self, audio: np.ndarray) -> np.ndarray:
        """Log-probabilities ``(frames, vocab)`` at ``hop`` samples per frame."""
        x = np.asarray(audio, np.float32).reshape(-1)
        if self._do_normalize and len(x):
            x = (x - x.mean()) / np.sqrt(x.var() + 1e-7)
        hop = self._hop
        win = int(self.window_s * SAMPLE_RATE) // hop * hop
        ctx = int(self.context_s * SAMPLE_RATE) // hop * hop
        if len(x) <= win + ctx:
            return self._logits(x)
        n_frames = int(np.ceil(len(x) / hop))
        padded = np.pad(x, (ctx, ctx + win))
        parts = []
        for start in range(0, len(x), win):
            seg = padded[start : start + win + 2 * ctx]
            lp = self._logits(seg)
            parts.append(lp[ctx // hop : ctx // hop + win // hop])
        return np.concatenate(parts)[:n_frames]

    # -- text -----------------------------------------------------------------

    def word_tokens(self, text: str) -> list[list[int]]:
        """Vocabulary ids per input word (empty when nothing is alignable)."""
        out = []
        for word in text.split():
            pieces = pp.normalize_word(
                word,
                language=self.language if self.normalize else None,
                numbers=self.normalize,
                romanize_text=self.romanize,
            )
            ids: list[int] = []
            for k, piece in enumerate(pieces):
                if k and self._delim is not None:
                    ids.append(self._delim)
                for ch in piece.upper() if self._upper else piece:
                    if ch not in self._vocab:  # é → e when only ASCII is known
                        ch = unicodedata.normalize("NFKD", ch)[:1]
                    if ch in self._vocab and self._vocab[ch] != self._blank:
                        ids.append(self._vocab[ch])
            out.append(ids)
        return out

    # -- alignment ------------------------------------------------------------

    def align(self, audio: np.ndarray, text: str) -> list[WordTiming]:
        words = text.split()
        self.last_repaired = []
        if not words:
            return []
        if self._net is None:
            self.load()
        audio = np.asarray(audio, np.float32).reshape(-1)
        duration = len(audio) / SAMPLE_RATE
        per_word = self.word_tokens(text)
        lp = self.emissions(audio)
        frame_s = self._hop / SAMPLE_RATE

        star = None
        if self.star != "none":
            star = lp.shape[1]
            lp = np.concatenate([lp, np.zeros((len(lp), 1), np.float32)], axis=1)
        targets: list[int] = []
        owner: list[int] = []  # word index per target; -1 for delimiter/star
        spoken = [i for i, ids in enumerate(per_word) if ids]
        if star is not None:  # both modes: unscripted speech before the text
            targets.append(star)
            owner.append(-1)
        for k, i in enumerate(spoken):
            if k:
                if self._delim is not None:
                    targets.append(self._delim)
                    owner.append(-1)
                if star is not None and self.star == "segment":
                    targets.append(star)
                    owner.append(-1)
            targets += per_word[i]
            owner += [i] * len(per_word[i])
        if star is not None:  # ... and after it
            targets.append(star)
            owner.append(-1)

        if not spoken:
            self.last_repaired = list(range(len(words)))
            return [WordTiming(w, 0.0, 0.0) for w in words]
        tgt = np.asarray(targets, np.int64)
        try:
            path = viterbi(np.ascontiguousarray(lp, np.float32), tgt, self._blank)
        except ValueError:
            # Too little audio for the text: spread words evenly, flag all.
            lens = [pp.spoken_len(w) for w in words]
            edges = np.concatenate([[0.0], np.cumsum(lens)]) / sum(lens) * duration
            self.last_repaired = list(range(len(words)))
            return [
                WordTiming(w, float(edges[i]), float(edges[i + 1]))
                for i, w in enumerate(words)
            ]
        spans = target_spans(path, len(tgt))
        unit_owner, unit_span = [], []
        for j, sp in enumerate(spans):
            if owner[j] >= 0 and sp is not None:
                unit_owner.append(owner[j])
                unit_span.append((sp[0] * frame_s, (sp[1] + 1) * frame_s))
        merged, missing = pp.merge_units(words, unit_owner, unit_span)
        merged = [
            WordTiming(w.word, min(w.start, duration), min(w.end, duration))
            for w in merged
        ]
        out, flagged = pp.finish(
            merged,
            duration=duration,
            suspects=missing,
            audio=audio,
            repair=self.repair,
            offset_ms=self.offset_ms,
            end_offset_ms=self.end_offset_ms,
        )
        self.last_repaired = flagged
        return out

    def describe(self) -> dict:
        d = super().describe()
        d.update(
            language=self.language,
            romanize=self.romanize,
            star=self.star,
            repair=self.repair,
            offset_ms=self.offset_ms,
            end_offset_ms=self.end_offset_ms,
        )
        return d
