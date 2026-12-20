"""© 2025–2026, Stefan Webb. Some Rights Reserved.

Except where otherwise noted, this work is licensed under a
Creative Commons Attribution-ShareAlike 4.0 International License
https://creativecommons.org/licenses/by-sa/4.0/deed.en

NVIDIA Parakeet TDT 0.6B (v2 English / v3 25 European languages) as a
pipeline ``StreamingASR``, through parakeet-mlx (Apache-2.0,
https://github.com/senstella/parakeet-mlx) on the Metal GPU.

Weights: ``mlx-community/parakeet-tdt-0.6b-v3`` (default) or
``mlx-community/parakeet-tdt-0.6b-v2``, both CC-BY-4.0 (attribution required),
~2.5 GB fp32 on disk, cast to bfloat16 on load (``dtype`` option).

Parakeet TDT is an *offline* FastConformer-TDT: its encoder was trained with
full attention, so any streaming use is an approximation that re-decodes and
revises text. Each update therefore carries the full current hypothesis in
``ASRUpdate.text`` and the engine broadcasts revisions. Two modes:

``mode="stream"``
    parakeet-mlx's ``StreamingParakeet`` (what ``model.transcribe_stream()``
    returns): local attention with ``context_size=(left, right)`` encoder
    frames (80 ms each) and a rotating KV cache. The last ``right x depth``
    frames are a draft region that is re-encoded and re-decoded on every call;
    tokens left of it are final. The default ``(256, 256)`` makes anything
    under ~20 s a draft, i.e. close to offline accuracy with a quadratic cost
    that is negligible for voice-agent turns; smaller ``right`` bounds the
    cost and the revision window but hurts accuracy. Audio is batched into
    ``chunk_ms`` pieces before each encoder call. parakeet-mlx computes the
    log-mel (with per-feature normalisation) on each piece separately, so very
    small chunks degrade accuracy; keep ``chunk_ms`` around 500 ms or more.

``mode="rerun"`` (default)
    Every ``chunk_ms`` of new audio, re-run the offline model on the whole
    utterance (mel normalised over the whole window). Past ``max_window_s``
    the tokens that ended more than ``commit_s`` before the window end are
    committed and their audio dropped, which bounds the cost of long turns.

Why rerun is the default: measured on an M-series Mac (shared GPU), one
encoder call costs ~60 ms almost independently of length (2 s: 60 ms,
12.7 s: 82 ms) and greedy TDT decoding ~10 ms per second of audio, so cost is
set by how often the model runs, not by how much audio it sees. Rerun mode
reached RTF ~0.33-0.37 with first text 0.5-1.0 s into the turn, against RTF
~0.65-0.83, a 2.4 s first text and ~400 ms flush for ``stream`` mode at
``(256, 256)`` and 480 ms chunks. Raise ``chunk_ms`` to cut compute, lower
it for snappier partials.

Latency: text for a word appears within ``chunk_ms`` plus one model pass and
is revised as more context arrives. ``flush`` pads 200 ms of silence and
decodes the remainder (~150-350 ms).

Caveat (from the research notes): chunked offline models roughly double WER
compared to a full-utterance pass; ``flush`` in ``rerun`` mode recovers
offline accuracy for the final text.

Token timings (``emits_timings``): parakeet-mlx tokens carry ``start`` /
``duration`` (TDT frame x 80 ms, duration from the TDT duration head),
relative to the audio of each decode call. ``rerun`` mode shifts them by the
audio already committed and dropped from the window. ``stream`` mode places
them at the encoder frames ``StreamingParakeet`` has finalised (finalised
tokens) or finalised including this call (draft tokens), derived from its
audio/mel buffer sizes, and maps mel frames back to audio samples per call
(``StreamingParakeet`` computes a centred log-mel on each piece, which adds
one frame and discards the sub-hop remainder per call, so mel time drifts
from audio time without this). Every revision (``ASRUpdate.text``) carries timings for the
whole hypothesis, committed tokens included, mapped onto the stripped/joined
text. ``timing_offset_ms`` (signed) is added to every time.

Calibration (``timing_offset_ms`` default, ``rerun`` mode): measured through
``VoicePipeline(asr="parakeet-tdt", vad="energy", turn="silence")`` on 4 clips
of single words synthesised with macOS ``say`` (trimmed, joined with
80-250 ms gaps and one 600 ms pause; 35 words). Raw times were already
unbiased (mean signed start error -0.2 ms), so the default is 0: start MAE
64 ms (40% within 50 ms, 86% within 100 ms), end MAE 105 ms. ``stream`` mode
at the default ``(256, 256)`` context measured +55 ms start bias, 83 ms start
MAE (not calibrated separately). ``say`` concatenations are out of domain;
treat the numbers as indicative.
"""

from __future__ import annotations

import numpy as np

from named_pipes import models
from named_pipes.stt.asr._timing import align_text, shift
from named_pipes.stt.pipeline.base import SAMPLE_RATE, ASRUpdate, StreamingASR

_FLUSH_PAD_S = 0.2
#: Calibrated ``timing_offset_ms`` (module docstring).
DEFAULT_TIMING_OFFSET_MS = 0.0


#: MLX buffer cache kept between passes; above this it is released.
_CACHE_LIMIT_BYTES = 1 << 30


class ParakeetTDTASR(StreamingASR):
    """Options:

    mode: ``"rerun"`` (default) or ``"stream"`` (parakeet-mlx StreamingParakeet).
    context_size: ``(left, right)`` attention context in 80 ms encoder frames
        for ``stream`` mode (default ``(256, 256)``).
    depth: encoder layers whose cache is exact across chunks (``stream``).
    chunk_ms: audio accumulated before each encoder call (default 640).
    dtype: ``"bfloat16"`` (default) or ``"float32"``/``"float16"``.
    max_window_s / commit_s: ``rerun`` mode window management.
    timing_offset_ms: signed correction added to token times (calibrated).
    """

    emits_timings = True

    def __init__(
        self,
        model: str | None = None,
        mode: str = "rerun",
        context_size: tuple[int, int] | list[int] = (256, 256),
        depth: int = 1,
        chunk_ms: int = 640,
        dtype: str = "bfloat16",
        max_window_s: float = 20.0,
        commit_s: float = 5.0,
        timing_offset_ms: float = DEFAULT_TIMING_OFFSET_MS,
        **_options,
    ):
        if mode not in ("stream", "rerun"):
            raise ValueError("mode must be 'stream' or 'rerun'")
        self.model = model or "mlx-community/parakeet-tdt-0.6b-v3"
        self.mode = mode
        self.context_size = (int(context_size[0]), int(context_size[1]))
        self.depth = int(depth)
        self.chunk_ms = int(chunk_ms)
        self.dtype = dtype
        self.max_window_s = float(max_window_s)
        self.commit_s = float(commit_s)
        self.timing_offset_ms = float(timing_offset_ms)
        self.latency_ms = self.chunk_ms
        self._pad = np.zeros(int(_FLUSH_PAD_S * SAMPLE_RATE), np.float32)
        self._m = None
        self._stream = None
        self._reset_state()

    # ------------------------------------------------------------------

    def load(self) -> None:
        if self._m is not None:
            return
        import mlx.core as mx
        from parakeet_mlx import from_pretrained
        from parakeet_mlx.audio import get_logmel

        self._mx = mx
        self._get_logmel = get_logmel
        # parakeet-mlx takes no revision: a model the registry lists is
        # fetched at the commit it pins, and loaded from that folder.
        pinned = models.pinned_files(self.model, ("config.json", "model.safetensors"))
        self._m = from_pretrained(pinned or self.model, dtype=getattr(mx, self.dtype))
        sr = self._m.preprocessor_config.sample_rate
        if sr != SAMPLE_RATE:  # all published Parakeet checkpoints are 16 kHz
            raise ValueError(f"{self.model}: expected 16 kHz model, got {sr}")
        if self.mode == "stream":
            # Switch to local attention once; StreamingParakeet would otherwise
            # rebuild every attention module on each utterance.
            self._m.encoder.set_attention_model("rel_pos_local_attn", self.context_size)
        self.reset()

    def reset(self) -> None:
        self._reset_state()
        self._release_cache()
        if self._m is not None and self.mode == "stream":
            from parakeet_mlx import StreamingParakeet

            self._stream = StreamingParakeet(
                self._m,
                self.context_size,
                self.depth,
                keep_original_attention=True,  # already switched in load()
            )

    def close(self) -> None:
        self._stream = None
        self._m = None
        self._release_cache()

    def _release_cache(self) -> None:
        """Return MLX's buffer cache between utterances: re-decoding a long
        window can otherwise leave several GB cached (5.3 GB after one 18 s
        chunk was measured on a 16 GB Mac)."""
        mx = getattr(self, "_mx", None)
        if mx is not None:
            mx.clear_cache()

    def describe(self) -> dict:
        d = super().describe()
        d.update(
            mode=self.mode, context_size=list(self.context_size), chunk_ms=self.chunk_ms
        )
        return d

    # ------------------------------------------------------------------

    def accept(self, audio: np.ndarray) -> list[ASRUpdate]:
        if self._m is None:
            self.load()
        a = np.asarray(audio, dtype=np.float32).reshape(-1)
        if a.size == 0:
            return []
        self._pending.append(a)
        self._pending_len += a.size
        self._audio_len += a.size
        chunk = max(1, int(self.chunk_ms * SAMPLE_RATE / 1000))
        if self._pending_len < chunk:
            return []
        return self._run(self._take_pending())

    def flush(self) -> list[ASRUpdate]:
        if self._m is None:
            return []
        tail = self._take_pending()
        if self._total == 0 and tail.size == 0:
            return []
        if self.mode == "rerun":  # every rerun pass already pads the window
            return self._run(tail, final=True)
        return self._run(np.concatenate([tail, self._pad]), final=True)

    # ------------------------------------------------------------------

    def _reset_state(self) -> None:
        self._pending: list[np.ndarray] = []
        self._pending_len = 0
        self._total = 0  # samples handed to the model this utterance
        self._text = ""
        self._audio_len = 0  # real samples accepted (flush padding excluded)
        # (text, start, end) tokens of the hypothesis, utterance clock
        self._committed_toks: list[tuple[str, float, float]] = []
        self._cur_toks: list[tuple[str, float, float]] = []
        # rerun mode
        self._window = np.zeros(0, np.float32)
        self._win_off = 0  # samples committed and dropped from the window
        self._committed = ""
        # stream mode: encoder frames StreamingParakeet has finalised, and
        # (first mel frame, its first audio sample) for every add_audio call
        self._final_frames = 0
        self._mel_total = 0
        self._stream_in = 0
        self._mel_segs: list[tuple[int, int]] = []

    def _take_pending(self) -> np.ndarray:
        if not self._pending:
            return np.zeros(0, np.float32)
        a = (
            self._pending[0]
            if len(self._pending) == 1
            else np.concatenate(self._pending)
        )
        self._pending = []
        self._pending_len = 0
        return a

    def _run(self, audio: np.ndarray, final: bool = False) -> list[ASRUpdate]:
        self._total += audio.size
        if self.mode == "stream":
            self._stream_add(audio)
            text = self._stream.result.text
        else:
            text = self._rerun(audio, final)
        if self._mx.get_cache_memory() > _CACHE_LIMIT_BYTES:
            self._mx.clear_cache()
        text = text.strip()
        if text == self._text:
            return []
        self._text = text
        return [ASRUpdate(text=text, timings=self._timings(text))]

    def _timings(self, text: str):
        off = self.timing_offset_ms / 1000.0
        hi = self._audio_len / SAMPLE_RATE
        toks = [
            (t, shift(a, off, hi), shift(b, off, hi))
            for t, a, b in self._committed_toks + self._cur_toks
        ]
        return align_text(text, toks)

    @staticmethod
    def _shifted(tokens, t0: float) -> list[tuple[str, float, float]]:
        return [(t.text, t0 + t.start, t0 + t.end) for t in tokens]

    def _stream_add(self, audio: np.ndarray) -> None:
        """``StreamingParakeet.add_audio`` plus the frame bookkeeping that puts
        its call-relative token times on the utterance clock."""
        st = self._stream
        hop = self._m.preprocessor_config.hop_length
        sub = self._m.encoder_config.subsampling_factor
        a0 = int(st.audio_buffer.shape[0])
        m0 = 0 if st.mel_buffer is None else int(st.mel_buffer.shape[1])
        n_fin = len(st.finalized_tokens)
        st.add_audio(self._mx.array(audio))
        m1 = 0 if st.mel_buffer is None else int(st.mel_buffer.shape[1])
        # add_audio's log-mel covers the whole hop-aligned buffer, centred:
        # n / hop + 1 frames, starting at the buffer's first sample.
        n_valid = (a0 + audio.size) // hop * hop
        new_mel = n_valid // hop + 1 if n_valid else 0
        if new_mel:
            self._mel_segs.append((self._mel_total, self._stream_in - a0))
        self._mel_total += new_mel
        self._stream_in += audio.size
        finalized = max(0, (m0 + new_mel - m1) // sub)
        f0 = self._final_frames
        self._final_frames += finalized
        self._committed_toks += self._stream_toks(st.finalized_tokens[n_fin:], f0)
        self._cur_toks = self._stream_toks(st.draft_tokens, self._final_frames)

    def _stream_toks(self, tokens, frame0: int) -> list[tuple[str, float, float]]:
        """Call-relative tokens (decoded from encoder frame ``frame0``) on the
        utterance clock, through the per-call mel-to-audio map."""
        pc = self._m.preprocessor_config
        mel_s = pc.hop_length / pc.sample_rate
        sub = self._m.encoder_config.subsampling_factor

        def to_s(t: float) -> float:
            mel = frame0 * sub + t / mel_s
            seg_mel, seg_sample = self._mel_segs[0] if self._mel_segs else (0, 0)
            for m, smp in self._mel_segs:
                if m > mel:
                    break
                seg_mel, seg_sample = m, smp
            return seg_sample / SAMPLE_RATE + (mel - seg_mel) * mel_s

        return [(t.text, to_s(t.start), to_s(t.end)) for t in tokens]

    def _rerun(self, audio: np.ndarray, final: bool) -> str:
        self._window = np.concatenate([self._window, audio])
        if self._window.size < self._m.preprocessor_config.hop_length:
            self._cur_toks = []
            return self._join(self._committed, "")
        # Parakeet emits nothing for a window that ends mid-word; trailing
        # silence makes the partial hypothesis appear (and is what flush adds).
        padded = np.concatenate([self._window, self._pad])
        mel = self._get_logmel(self._mx.array(padded), self._m.preprocessor_config)
        result = self._m.generate(mel)[0]
        t0 = self._win_off / SAMPLE_RATE
        self._cur_toks = self._shifted(result.tokens, t0)
        win_s = self._window.size / SAMPLE_RATE
        if not final and win_s > self.max_window_s:
            cut = self._commit_point(result.tokens, win_s - self.commit_s)
            if cut is not None:
                i, cut_s = cut
                toks = result.tokens
                self._committed = self._join(
                    self._committed, "".join(t.text for t in toks[: i + 1])
                )
                self._committed_toks += self._shifted(toks[: i + 1], t0)
                self._cur_toks = self._shifted(toks[i + 1 :], t0)
                cut = int(cut_s * SAMPLE_RATE)
                self._window = self._window[cut:]
                self._win_off += cut
                return self._join(
                    self._committed, "".join(t.text for t in toks[i + 1 :])
                )
        return self._join(self._committed, result.text)

    @staticmethod
    def _commit_point(tokens, limit_s: float) -> tuple[int, float] | None:
        """Last token index ending a word (preferably a sentence) before
        ``limit_s``, and the audio position to cut at (next word's start)."""
        best_word = best_sent = None
        for i in range(len(tokens) - 1):
            if tokens[i].end > limit_s:
                break
            if not tokens[i + 1].text.startswith(" "):
                continue  # next token continues the same word
            best_word = i
            if tokens[i].text.rstrip()[-1:] in ".?!":
                best_sent = i
        i = best_sent if best_sent is not None else best_word
        if i is None:
            return None
        cut_s = max(tokens[i].end, tokens[i + 1].start - 0.08)
        return i, cut_s

    @staticmethod
    def _join(a: str, b: str) -> str:
        a, b = a.strip(), b.strip()
        return f"{a} {b}".strip() if a and b else (a or b)
