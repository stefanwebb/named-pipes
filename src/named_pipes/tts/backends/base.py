"""
© 2025–2026, Stefan Webb. Some Rights Reserved.

Except where otherwise noted, this work is licensed under a
Creative Commons Attribution-ShareAlike 4.0 International License
https://creativecommons.org/licenses/by-sa/4.0/deed.en

Backend interface for the TTS server.

A backend turns text into a stream of float32 PCM chunks. The server calls
every backend method from one dedicated owner thread (see
``named_pipes.tts.worker``), so a backend never has to be thread-safe, and
MLX models are loaded and run on the same thread, as MLX requires.

The only exception is ``cancel``: a ``threading.Event`` handed to
``synthesize`` that another thread may set at any time. Backends should
check it between chunks and stop promptly.
"""

from __future__ import annotations

import json
import threading
from abc import ABC, abstractmethod
from collections.abc import Iterator
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from named_pipes.tts.catalog import ModelProfile

VOICE_CACHE_DIR = Path.home() / ".cache" / "named-pipes" / "voices"


@dataclass
class AudioChunk:
    """A piece of synthesised audio: mono float32 PCM in [-1, 1]."""

    pcm: np.ndarray
    sample_rate: int

    @property
    def seconds(self) -> float:
        return len(self.pcm) / float(self.sample_rate) if self.sample_rate else 0.0


@dataclass
class VoiceInfo:
    id: str
    lang: str | None = None
    cloned: bool = False

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class SynthesisRequest:
    text: str
    voice: str | None = None
    lang: str | None = None
    speed: float = 1.0
    extra: dict = field(default_factory=dict)


@dataclass
class ClonedVoice:
    name: str
    ref_audio: str
    ref_text: str | None = None
    state_path: str | None = None


class VoiceStore:
    """Cloned voices for one model, persisted as JSON under
    ``~/.cache/named-pipes/voices/<model>/voices.json``."""

    def __init__(self, model_key: str, root: Path | None = None, persist=True):
        safe = model_key.replace("/", "__")
        self.dir = (root or VOICE_CACHE_DIR) / safe
        self._path = self.dir / "voices.json"
        self._persist = persist
        self._lock = threading.Lock()
        self._voices: dict[str, ClonedVoice] = {}
        if persist and self._path.exists():
            try:
                data = json.loads(self._path.read_text())
                for name, v in data.items():
                    self._voices[name] = ClonedVoice(**v)
            except (OSError, ValueError, TypeError):
                pass

    def get(self, name: str | None) -> ClonedVoice | None:
        if name is None:
            return None
        with self._lock:
            return self._voices.get(name)

    def add(self, voice: ClonedVoice) -> None:
        with self._lock:
            self._voices[voice.name] = voice
            if self._persist:
                self.dir.mkdir(parents=True, exist_ok=True)
                self._path.write_text(
                    json.dumps({k: asdict(v) for k, v in self._voices.items()})
                )

    def names(self) -> list[str]:
        with self._lock:
            return list(self._voices)


class TTSBackend(ABC):
    """Base class for TTS backends."""

    name = "base"

    def __init__(self, profile: ModelProfile, options: dict | None = None):
        self.profile = profile
        self.options = dict(options or {})
        self.sample_rate: int = profile.sample_rate
        self.voice_store = VoiceStore(
            profile.hub_id, persist=self.options.get("persist_voices", True)
        )

    # --- lifecycle --------------------------------------------------------

    @abstractmethod
    def load(self) -> None:
        """Load weights. Called once, on the owner thread."""

    def warmup(self) -> None:
        """Run a short synthesis so the first real request is fast."""
        if self.profile.requires_reference:
            return
        for _ in self.synthesize(
            SynthesisRequest(text="Hello."), cancel=threading.Event()
        ):
            pass

    def close(self) -> None:
        """Release resources."""

    # --- synthesis --------------------------------------------------------

    @abstractmethod
    def synthesize(
        self, request: SynthesisRequest, cancel: threading.Event
    ) -> Iterator[AudioChunk]:
        """Yield audio chunks for *request* until done or *cancel* is set."""

    # --- voices -----------------------------------------------------------

    def voices(self) -> list[VoiceInfo]:
        out = [VoiceInfo(id=v) for v in self.profile.voices]
        out += [VoiceInfo(id=n, cloned=True) for n in self.voice_store.names()]
        return out

    def clone_voice(
        self, name: str, ref_audio: str, ref_text: str | None = None
    ) -> VoiceInfo:
        """Register a cloned voice called *name* from a reference recording."""
        if self.profile.clone is None:
            raise NotImplementedError(
                f"model '{self.profile.alias}' does not support voice cloning"
            )
        if not Path(ref_audio).expanduser().exists() and "://" not in ref_audio:
            raise FileNotFoundError(ref_audio)
        if self.profile.clone == "ref_audio+text" and not ref_text:
            raise ValueError(
                f"model '{self.profile.alias}' needs the reference transcript "
                "('text') to clone a voice"
            )
        if self.profile.clone == "voice_file" and not ref_audio.endswith(
            ".safetensors"
        ):
            raise ValueError(
                f"model '{self.profile.alias}' clones from a .safetensors voice "
                "file, not a recording"
            )
        self.voice_store.add(
            ClonedVoice(
                name=name,
                ref_audio=str(Path(ref_audio).expanduser())
                if "://" not in ref_audio
                else ref_audio,
                ref_text=ref_text,
            )
        )
        return VoiceInfo(id=name, cloned=True)


def to_float32_mono(audio) -> np.ndarray:
    """Convert an mx/torch/numpy array of any shape to 1-D float32."""
    if hasattr(audio, "detach"):  # torch
        audio = audio.detach().cpu().float().numpy()
    arr = np.asarray(audio, dtype=np.float32)
    if arr.ndim > 1:
        # (channels, samples) or (samples, channels): average the channel axis.
        axis = 0 if arr.shape[0] < arr.shape[-1] else -1
        arr = arr.mean(axis=axis)
    return np.ascontiguousarray(arr.reshape(-1))
