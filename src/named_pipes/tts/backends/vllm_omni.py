"""
© 2025–2026, Stefan Webb. Some Rights Reserved.

Except where otherwise noted, this work is licensed under a
Creative Commons Attribution-ShareAlike 4.0 International License
https://creativecommons.org/licenses/by-sa/4.0/deed.en

vLLM-Omni backend (Linux / CUDA).

Talks to a running ``vllm serve <model> --omni`` over its OpenAI-compatible
``/v1/audio/speech`` endpoint, asking for raw 16-bit PCM and reading the
response body incrementally so playback starts before the whole clip is
ready. Uses only the standard library.

Options (``TTSConfig.backend_options``):
    base_url      default ``http://127.0.0.1:8000``
    sample_rate   PCM rate the server returns, default 24000
    timeout       seconds, default 120
"""

from __future__ import annotations

import json
import threading
import urllib.request
from collections.abc import Iterator

import numpy as np

from named_pipes.tts.backends.base import AudioChunk, SynthesisRequest, TTSBackend

_READ_BYTES = 9600  # 0.2 s of 24 kHz s16le


class VllmOmniBackend(TTSBackend):
    name = "vllm_omni"

    def __init__(self, profile, options=None):
        super().__init__(profile, options)
        self.base_url = str(self.options.get("base_url", "http://127.0.0.1:8000"))
        self.sample_rate = int(self.options.get("sample_rate", 24_000))
        self.timeout = float(self.options.get("timeout", 120))
        self.model = str(self.options.get("model", profile.hub_id))

    def load(self) -> None:
        # Fail fast if the server is not reachable.
        req = urllib.request.Request(self.base_url.rstrip("/") + "/v1/models")
        with urllib.request.urlopen(req, timeout=10):
            pass

    def warmup(self) -> None:
        pass

    def synthesize(
        self, request: SynthesisRequest, cancel: threading.Event
    ) -> Iterator[AudioChunk]:
        body = {
            "model": self.model,
            "input": request.text,
            "response_format": "pcm",
            "stream": True,
        }
        voice = request.voice or self.profile.default_voice
        if voice:
            body["voice"] = voice
        if request.speed and request.speed != 1.0:
            body["speed"] = request.speed
        if request.lang:
            body["language"] = request.lang
        body.update(request.extra or {})
        req = urllib.request.Request(
            self.base_url.rstrip("/") + "/v1/audio/speech",
            data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        leftover = b""
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            while not cancel.is_set():
                data = resp.read(_READ_BYTES)
                if not data:
                    break
                data = leftover + data
                usable = len(data) - (len(data) % 2)
                leftover = data[usable:]
                if usable:
                    pcm = np.frombuffer(data[:usable], dtype="<i2").astype(np.float32)
                    yield AudioChunk(pcm=pcm / 32768.0, sample_rate=self.sample_rate)
