"""
© 2025–2026, Stefan Webb. Some Rights Reserved.

Except where otherwise noted, this work is licensed under a
Creative Commons Attribution-ShareAlike 4.0 International License
https://creativecommons.org/licenses/by-sa/4.0/deed.en

Kyutai Pocket TTS on the CPU (the ``pocket-tts`` package).

Pocket TTS is a 100M model that runs faster than real time on two CPU
cores, so it leaves the Metal GPU to the chat model. It streams audio and
clones a voice from a short recording; cloned speaker states are cached as
``.safetensors`` so they load instantly next time.
"""

from __future__ import annotations

import inspect
import threading
from collections.abc import Iterator
from pathlib import Path

from named_pipes.tts.backends.base import (
    AudioChunk,
    ClonedVoice,
    SynthesisRequest,
    TTSBackend,
    VoiceInfo,
    to_float32_mono,
)


class PocketTTSBackend(TTSBackend):
    name = "pocket_tts"

    def __init__(self, profile, options=None):
        super().__init__(profile, options)
        self._model = None
        self._language: str | None = None
        self._states: dict[str, object] = {}

    def load(self) -> None:
        self._load_language(self.options.get("lang"))

    def _load_language(self, lang: str | None) -> None:
        from pocket_tts import TTSModel

        language = self.profile.resolve_lang(lang)
        kwargs = {}
        if language and language != "english":
            kwargs["language"] = language
        self._model = TTSModel.load_model(**kwargs)
        self._language = language
        self._states.clear()
        self.sample_rate = int(self._model.sample_rate)

    def _state_for(self, voice: str | None):
        voice = voice or self.profile.default_voice
        if voice in self._states:
            return self._states[voice]
        cloned = self.voice_store.get(voice)
        if cloned is not None:
            source = cloned.state_path or cloned.ref_audio
            state = self._model.get_state_for_audio_prompt(
                Path(source) if "://" not in source else source, truncate=True
            )
        else:
            state = self._model.get_state_for_audio_prompt(voice)
        self._states[voice] = state
        return state

    def synthesize(
        self, request: SynthesisRequest, cancel: threading.Event
    ) -> Iterator[AudioChunk]:
        if self._model is None:
            raise RuntimeError("model not loaded")
        wanted = self.profile.resolve_lang(request.lang)
        if request.lang and wanted != self._language:
            self._load_language(request.lang)
        state = self._state_for(request.voice)
        kwargs = {}
        if "stop" in inspect.signature(self._model.generate_audio_stream).parameters:
            kwargs["stop"] = cancel  # pocket-tts >= 4 stops mid-chunk
        for chunk in self._model.generate_audio_stream(state, request.text, **kwargs):
            if cancel.is_set():
                break
            pcm = to_float32_mono(chunk)
            if pcm.size:
                yield AudioChunk(pcm=pcm, sample_rate=self.sample_rate)

    def clone_voice(
        self, name: str, ref_audio: str, ref_text: str | None = None
    ) -> VoiceInfo:
        from pocket_tts import export_model_state

        src = Path(ref_audio).expanduser()
        if not src.exists():
            raise FileNotFoundError(ref_audio)
        state = self._model.get_state_for_audio_prompt(src, truncate=True)
        self.voice_store.dir.mkdir(parents=True, exist_ok=True)
        state_path = self.voice_store.dir / f"{name}.safetensors"
        export_model_state(state, state_path)
        self._states[name] = state
        self.voice_store.add(
            ClonedVoice(
                name=name,
                ref_audio=str(src),
                ref_text=ref_text,
                state_path=str(state_path),
            )
        )
        return VoiceInfo(id=name, cloned=True)

    def close(self) -> None:
        self._model = None
        self._states.clear()
