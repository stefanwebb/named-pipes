"""© 2025–2026, Stefan Webb. Some Rights Reserved.

Except where otherwise noted, this work is licensed under a
Creative Commons Attribution-ShareAlike 4.0 International License
https://creativecommons.org/licenses/by-sa/4.0/deed.en

Voxtral Mini 4B Realtime as a pipeline ``StreamingASR``.

Wraps the vendored incremental MLX decoder in ``named_pipes.stt.voxtral``: the
same encoder-step / prefill / per-token decode logic as
``voxtral.stream.stream_transcribe``, re-expressed as ``accept``/``flush`` so the
pipeline (not the decoder) owns the microphone, the VAD and the endpointing.

Model: ``mlx-community/Voxtral-Mini-4B-Realtime-6bit`` (Apache-2.0, 13
languages). One audio token is 80 ms; the decoder runs ``num_delay_tokens`` (6,
~480 ms) behind the audio, and ``flush`` feeds 17 tokens of right padding so the
tail of the utterance is decoded. On a model EOS mid-utterance the decoder
resets and re-prefills on the next audio, and the update carries ``eou=True``.

Token timings (``emits_timings``). Decoder position ``p`` reads audio token
``p`` (the first ``N_LEFT_PAD_TOKENS`` are left padding) and, with the fixed
``num_delay_tokens`` delay, the text token it writes belongs to audio token
``p - num_delay_tokens``. A text token sampled at position ``q`` therefore
gets the raw time ``(q - N_LEFT_PAD_TOKENS - num_delay_tokens) x 80 ms`` from
the first sample after ``reset()``, spanning one 80 ms token; after a
mid-utterance EOS the clock continues from the audio consumed so far.
``timing_offset_ms`` (signed) is added to every time.

Calibration (``timing_offset_ms`` default): measured through
``VoicePipeline(asr="voxtral", vad="energy", turn="silence")`` on 4 clips of
single words synthesised with macOS ``say`` and concatenated with known gaps
(80-250 ms, one 600 ms pause; 35 words). The raw grid times were late by
+457 ms on average (word starts): the text token appears around the end of
the word plus ~170 ms, not at its onset, so the default is -460 ms. After it:
start MAE 91 ms (43% within 50 ms, 57% within 100 ms); end MAE 299 ms (one
80 ms token span per token under-estimates word ends). ``say`` concatenations
are out of domain; treat the numbers as indicative.
"""

from __future__ import annotations

import numpy as np

from named_pipes.stt.asr._timing import shift
from named_pipes.stt.pipeline.base import (
    SAMPLE_RATE,
    ASRUpdate,
    StreamingASR,
    TokenTiming,
)

N_LEFT_PAD_TOKENS = 32
N_RIGHT_PAD_TOKENS = 17
SLIDING_WINDOW = 8192
TOKEN_S = 0.08  # one audio (and text) token
DEFAULT_TIMING_OFFSET_MS = -460.0


class VoxtralASR(StreamingASR):
    emits_eou = True
    emits_timings = True
    latency_ms = 480

    def __init__(
        self,
        model: str | None = None,
        temperature: float = 0.0,
        model_cache: dict | None = None,
        timing_offset_ms: float = DEFAULT_TIMING_OFFSET_MS,
        **_options,
    ):
        self.model = model or "mlx-community/Voxtral-Mini-4B-Realtime-6bit"
        self.temperature = temperature
        self.timing_offset_ms = float(timing_offset_ms)
        # Shared with the legacy stream_transcribe path so both reuse one load.
        self._cache = model_cache if model_cache is not None else {}
        self._ready = False

    # ------------------------------------------------------------------

    def load(self) -> None:
        if self._ready:
            return
        import mlx.core as mx

        from named_pipes.stt.voxtral import _build_prompt_tokens, load_model
        from named_pipes.stt.voxtral.audio import SAMPLES_PER_TOKEN

        if "model" not in self._cache:
            m, sp, cfg = load_model(self.model)
            self._cache.update(model=m, sp=sp, config=cfg)
        self._mx = mx
        self._m = self._cache["model"]
        self._sp = self._cache["sp"]
        self._spt = SAMPLES_PER_TOKEN
        prompt_tokens, n_delay = _build_prompt_tokens(self._sp)
        self._prefix_len = len(prompt_tokens)
        self._eos = self._sp.eos_id
        self._t_cond = self._m.time_embedding(mx.array([n_delay], dtype=mx.float32))
        self._text_embeds = self._m.language_model.embed(mx.array([prompt_tokens]))[0]
        mx.eval(self._t_cond, self._text_embeds)
        self._n_layers = len(self._m.language_model.layers)
        self._ready = True
        self.reset()

    def reset(self) -> None:
        self._t_base = 0  # samples consumed by streams ended on a model EOS
        self._n_in = 0  # samples passed to accept() since reset()
        self._ws_hold: tuple[str, float] | None = None  # held blank token
        self._reset_stream()

    def _reset_stream(self) -> None:
        self._kv = None
        self._y = None
        self._audio_tail = None
        self._conv1_tail = None
        self._conv2_tail = None
        self._enc_cache = None
        self._ds_buf = None
        self._pending = np.zeros(0, dtype=np.float32)
        self._embeds = None
        self._n_fed = 0
        self._n_decoded = 0
        self._first = True
        self._prefilled = False

    # ------------------------------------------------------------------

    def _decode_text(self, token_id: int) -> str:
        from mistral_common.tokens.tokenizers.base import SpecialTokenPolicy

        return self._sp.decode(
            [token_id], special_token_policy=SpecialTokenPolicy.IGNORE
        )

    def _sample(self, logits):
        mx = self._mx
        if self.temperature <= 0:
            return mx.argmax(logits[0, -1:], axis=-1).squeeze()
        return mx.random.categorical(logits[0, -1:] / self.temperature).squeeze()

    def _encode(self, chunk: np.ndarray):
        from named_pipes.stt.voxtral.audio import log_mel_spectrogram_step

        mel, self._audio_tail = log_mel_spectrogram_step(chunk, self._audio_tail)
        new, self._conv1_tail, self._conv2_tail, self._enc_cache, self._ds_buf = (
            self._m.encode_step(
                mel, self._conv1_tail, self._conv2_tail, self._enc_cache, self._ds_buf
            )
        )
        if new is not None:
            self._mx.eval(new)
        return new

    def _emit(self, text: str, pos: int, out: list[ASRUpdate]) -> None:
        """Append the delta for ``text``, the token fed back at decoder position
        ``pos`` (i.e. sampled at ``pos - 1``), with its timing.

        A whitespace-only token is held and prepended to the next token, so a
        word boundary is never carried by a token that
        :func:`~named_pipes.stt.pipeline.base.tokens_to_words` skips.
        """
        t0 = (self._t_base + (pos - self._prefix_len) * self._spt) / SAMPLE_RATE
        if self._ws_hold is not None:
            held, h0 = self._ws_hold
            self._ws_hold = None
            text, t0 = held + text, h0
        if not text.strip():
            self._ws_hold = (text, t0)
            return
        out.append(self._timed(text, t0, t0 + TOKEN_S))

    def _timed(self, text: str, t0: float, t1: float) -> ASRUpdate:
        off = self.timing_offset_ms / 1000.0
        hi = self._n_in / SAMPLE_RATE
        timing = TokenTiming(text, shift(t0, off, hi), shift(t1, off, hi))
        return ASRUpdate(delta=text, timings=[timing])

    def _release_ws(self, out: list[ASRUpdate]) -> None:
        if self._ws_hold is not None:
            held, h0 = self._ws_hold
            self._ws_hold = None
            out.append(self._timed(held, h0, h0))

    def _decode_steps(self, embeds, n: int, out: list[ASRUpdate]) -> tuple[int, bool]:
        mx = self._mx
        for i in range(n):
            tok_embed = self._m.language_model.embed(self._y.reshape(1, 1))[0, 0]
            step = (embeds[i] + tok_embed)[None, None, :]
            logits = self._m.decode(step, self._t_cond, mask=None, cache=self._kv)
            next_y = self._sample(logits)
            mx.async_eval(next_y)
            token_id = self._y.item()
            if token_id == self._eos:
                return i, True
            text = self._decode_text(token_id)
            if text:
                self._emit(text, self._n_decoded + i, out)
            if i > 0 and i % 256 == 0:
                mx.clear_cache()
            self._y = next_y
        return n, False

    def _restart_after_eos(self, out: list[ASRUpdate]) -> None:
        out.append(ASRUpdate(eou=True))
        pending = self._pending
        self._t_base += self._n_fed
        self._reset_stream()
        self._pending = pending

    def accept(self, audio: np.ndarray) -> list[ASRUpdate]:
        if not self._ready:
            self.load()
        mx = self._mx
        from named_pipes.stt.voxtral.cache import RotatingKVCache

        out: list[ASRUpdate] = []
        self._n_in += len(audio)
        self._pending = np.concatenate([self._pending, audio.astype(np.float32)])
        spt = self._spt
        if len(self._pending) < spt:
            return out

        n_feed = (len(self._pending) // spt) * spt
        chunk = self._pending[:n_feed]
        self._pending = self._pending[n_feed:]
        self._n_fed += n_feed
        if self._first:
            chunk = np.concatenate(
                [np.zeros(N_LEFT_PAD_TOKENS * spt, np.float32), chunk]
            )
            self._first = False
        new = self._encode(chunk)
        if new is not None:
            self._embeds = (
                new if self._embeds is None else mx.concatenate([self._embeds, new])
            )
        if self._embeds is None:
            return out

        safe_total = N_LEFT_PAD_TOKENS + self._n_fed // spt
        if not self._prefilled:
            if self._n_decoded + self._embeds.shape[0] < self._prefix_len:
                return out
            self._kv = [RotatingKVCache(SLIDING_WINDOW) for _ in range(self._n_layers)]
            prefix = (self._text_embeds + self._embeds[: self._prefix_len])[None, :, :]
            logits = self._m.decode(prefix, self._t_cond, "causal", self._kv)
            mx.eval(logits, *[x for c in self._kv for x in (c.keys, c.values)])
            self._y = self._sample(logits)
            mx.async_eval(self._y)
            self._embeds = self._embeds[self._prefix_len :]
            self._n_decoded = self._prefix_len
            self._prefilled = True

        n = min(self._embeds.shape[0], safe_total - self._n_decoded)
        if n <= 0:
            return out
        consumed, hit_eos = self._decode_steps(self._embeds, n, out)
        self._n_decoded += consumed
        self._embeds = (
            self._embeds[consumed:] if self._embeds.shape[0] > consumed else None
        )
        if hit_eos:
            self._restart_after_eos(out)
        return out

    def flush(self) -> list[ASRUpdate]:
        if not self._ready:
            self.load()
        mx = self._mx
        out: list[ASRUpdate] = []
        if self._kv is not None and self._y is not None:
            right = np.zeros(N_RIGHT_PAD_TOKENS * self._spt, dtype=np.float32)
            new = self._encode(np.concatenate([self._pending, right]))
            if new is not None:
                final = (
                    new if self._embeds is None else mx.concatenate([self._embeds, new])
                )
                n = final.shape[0]
                _, hit_eos = self._decode_steps(final, n, out)
                if not hit_eos and self._y is not None:
                    token_id = self._y.item()
                    if token_id != self._eos:
                        text = self._decode_text(token_id)
                        if text:
                            self._emit(text, self._n_decoded + n, out)
        elif len(self._pending) or self._embeds is not None:
            # Utterance shorter than the prefill (~3 s incl. left pad): feed
            # right padding so the prefix fills, then decode everything.
            right = np.zeros(N_RIGHT_PAD_TOKENS * self._spt, dtype=np.float32)
            n_in = self._n_in
            out.extend(self.accept(right))
            self._n_in = n_in  # padding is not audio: keep the clamp
            if self._kv is not None:
                out.extend(self.flush())
                return out
        self._release_ws(out)
        self.reset()
        return out
