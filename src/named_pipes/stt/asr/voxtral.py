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
"""

from __future__ import annotations

import numpy as np

from named_pipes.stt.pipeline.base import ASRUpdate, StreamingASR

N_LEFT_PAD_TOKENS = 32
N_RIGHT_PAD_TOKENS = 17
SLIDING_WINDOW = 8192


class VoxtralASR(StreamingASR):
    emits_eou = True
    latency_ms = 480

    def __init__(
        self,
        model: str | None = None,
        temperature: float = 0.0,
        model_cache: dict | None = None,
        **_options,
    ):
        self.model = model or "mlx-community/Voxtral-Mini-4B-Realtime-6bit"
        self.temperature = temperature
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
                out.append(ASRUpdate(delta=text))
            if i > 0 and i % 256 == 0:
                mx.clear_cache()
            self._y = next_y
        return n, False

    def _restart_after_eos(self, out: list[ASRUpdate]) -> None:
        out.append(ASRUpdate(eou=True))
        pending = self._pending
        self.reset()
        self._pending = pending

    def accept(self, audio: np.ndarray) -> list[ASRUpdate]:
        if not self._ready:
            self.load()
        mx = self._mx
        from named_pipes.stt.voxtral.cache import RotatingKVCache

        out: list[ASRUpdate] = []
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
                _, hit_eos = self._decode_steps(final, final.shape[0], out)
                if not hit_eos and self._y is not None:
                    token_id = self._y.item()
                    if token_id != self._eos:
                        text = self._decode_text(token_id)
                        if text:
                            out.append(ASRUpdate(delta=text))
        elif len(self._pending) or self._embeds is not None:
            # Utterance shorter than the prefill (~3 s incl. left pad): feed
            # right padding so the prefix fills, then decode everything.
            right = np.zeros(N_RIGHT_PAD_TOKENS * self._spt, dtype=np.float32)
            out.extend(self.accept(right))
            if self._kv is not None:
                out.extend(self.flush())
                return out
        self.reset()
        return out
