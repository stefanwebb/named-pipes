"""
© 2025–2026, Stefan Webb. Some Rights Reserved.

Except where otherwise noted, this work is licensed under a
Creative Commons Attribution-ShareAlike 4.0 International License
https://creativecommons.org/licenses/by-sa/4.0/deed.en

Test-tone backend: one short tone per word, no model and no dependencies
beyond numpy. Use it to exercise the server, the audio path and clients on
any platform (``cpipe --serve tts --tts-model sine``).
"""

from __future__ import annotations

import threading
import time
from collections.abc import Iterator

import numpy as np

from named_pipes.tts.backends.base import AudioChunk, SynthesisRequest, TTSBackend

_BASE_HZ = {"low": 220.0, "mid": 330.0, "high": 440.0}


class SineBackend(TTSBackend):
    name = "sine"

    def __init__(self, profile, options=None):
        super().__init__(profile, options)
        self.sample_rate = int(self.options.get("sample_rate", 24_000))
        self.word_seconds = float(self.options.get("word_seconds", 0.12))
        # Optional delay per chunk, to simulate a slow model in tests.
        self.chunk_delay = float(self.options.get("chunk_delay", 0.0))
        self.load_thread: int | None = None
        self.synth_threads: set[int] = set()

    def load(self) -> None:
        self.load_thread = threading.get_ident()

    def warmup(self) -> None:
        pass

    def synthesize(
        self, request: SynthesisRequest, cancel: threading.Event
    ) -> Iterator[AudioChunk]:
        self.synth_threads.add(threading.get_ident())
        voice = request.voice or self.profile.default_voice or "mid"
        cloned = self.voice_store.get(voice)
        base = _BASE_HZ.get(voice, 275.0 if cloned else 330.0)
        n = max(1, int(self.sample_rate * self.word_seconds / max(request.speed, 0.1)))
        t = np.arange(n, dtype=np.float32) / self.sample_rate
        envelope = np.hanning(n).astype(np.float32)
        for i, word in enumerate(request.text.split()):
            if cancel.is_set():
                return
            if self.chunk_delay:
                time.sleep(self.chunk_delay)
            freq = base * (1.0 + 0.05 * (len(word) % 5))
            pcm = 0.2 * envelope * np.sin(2 * np.pi * freq * t, dtype=np.float32)
            yield AudioChunk(pcm=pcm.astype(np.float32), sample_rate=self.sample_rate)
