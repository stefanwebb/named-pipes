"""
© 2025–2026, Stefan Webb. Some Rights Reserved.

Except where otherwise noted, this work is licensed under a
Creative Commons Attribution-ShareAlike 4.0 International License
https://creativecommons.org/licenses/by-sa/4.0/deed.en

mlx-audio backend: one class for every mlx-audio TTS model.

mlx-audio exposes the same ``load_model(id)`` / ``model.generate(text, ...)``
API for all its models; what differs is the keyword names (``voice``,
``lang_code``, ``ref_audio`` …) and whether ``stream=True`` is supported.
Those differences live in the model's :class:`ModelProfile`.
"""

from __future__ import annotations

import inspect
import threading
from collections.abc import Iterator

from named_pipes import models
from named_pipes.tts.backends.base import (
    AudioChunk,
    SynthesisRequest,
    TTSBackend,
    to_float32_mono,
)
from named_pipes.tts.catalog import (
    CLONE_REF_AUDIO,
    CLONE_REF_AUDIO_TEXT,
    CLONE_VOICE_FILE,
)


class MlxAudioBackend(TTSBackend):
    name = "mlx_audio"

    def __init__(self, profile, options=None):
        super().__init__(profile, options)
        self._model = None
        self._accepts_any_kwarg = True
        self._params: set[str] = set()
        interval = self.options.get("streaming_interval")
        self.streaming_interval = float(interval or profile.streaming_interval)

    def load(self) -> None:
        from mlx_audio.tts.utils import load_model

        # A model the registry lists is always the revision it pins.
        hub_id = self.profile.hub_id
        self._model = load_model(hub_id, **models.pin(hub_id))
        sr = getattr(self._model, "sample_rate", None)
        if isinstance(sr, int) and sr > 0:
            self.sample_rate = sr
        try:
            sig = inspect.signature(self._model.generate)
            self._params = set(sig.parameters)
            self._accepts_any_kwarg = any(
                p.kind is inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
            )
        except (TypeError, ValueError):
            self._accepts_any_kwarg = True

    # ------------------------------------------------------------------

    def build_kwargs(self, request: SynthesisRequest) -> dict:
        """Translate a request into this model's ``generate()`` keywords."""
        p = self.profile
        kwargs: dict = dict(p.generate_kwargs)
        kwargs.update(self.options.get("generate_kwargs") or {})

        voice = request.voice or p.default_voice
        cloned = self.voice_store.get(voice)
        if cloned is not None:
            if p.clone == CLONE_VOICE_FILE:
                kwargs["voice"] = cloned.ref_audio
            elif p.clone in (CLONE_REF_AUDIO, CLONE_REF_AUDIO_TEXT):
                kwargs["ref_audio"] = cloned.ref_audio
                if cloned.ref_text:
                    kwargs["ref_text"] = cloned.ref_text
            kwargs.update(p.clone_kwargs)
        elif voice and voice != "default" and p.voice_kwarg:
            kwargs[p.voice_kwarg] = voice

        lang = p.resolve_lang(request.lang)
        if lang is not None and p.lang_kwarg:
            kwargs[p.lang_kwarg] = lang

        if p.supports_speed and request.speed and request.speed != 1.0:
            kwargs["speed"] = float(request.speed)

        if p.streams:
            kwargs["stream"] = True
            kwargs["streaming_interval"] = self.streaming_interval

        kwargs.update(request.extra or {})
        return self._filter(kwargs)

    def _filter(self, kwargs: dict) -> dict:
        if self._accepts_any_kwarg or not self._params:
            return kwargs
        return {k: v for k, v in kwargs.items() if k in self._params}

    def synthesize(
        self, request: SynthesisRequest, cancel: threading.Event
    ) -> Iterator[AudioChunk]:
        if self._model is None:
            raise RuntimeError("model not loaded")
        if (
            self.profile.requires_reference
            and self.voice_store.get(request.voice) is None
        ):
            raise ValueError(
                f"model '{self.profile.alias}' needs a cloned voice: "
                "send clone_voice first, then set_voice"
            )
        gen = self._model.generate(request.text, **self.build_kwargs(request))
        try:
            for result in gen:
                if cancel.is_set():
                    break
                pcm = to_float32_mono(result.audio)
                if pcm.size == 0:
                    continue
                sr = getattr(result, "sample_rate", None) or self.sample_rate
                yield AudioChunk(pcm=pcm, sample_rate=int(sr))
        finally:
            close = getattr(gen, "close", None)
            if close is not None:
                close()

    def close(self) -> None:
        self._model = None
