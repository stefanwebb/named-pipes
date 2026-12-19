"""
© 2025–2026, Stefan Webb. Some Rights Reserved.

Except where otherwise noted, this work is licensed under a
Creative Commons Attribution-ShareAlike 4.0 International License
https://creativecommons.org/licenses/by-sa/4.0/deed.en

Model registry — catalogue of known models, the server type(s) they work
with, and the backend(s) each is compatible with.
"""

# TODO: Make the registry load from a toml or json file
# TODO: Make chat.server.Backend enum derive from registry

from dataclasses import dataclass
from enum import Enum

from named_pipes.interfaces import (
    AMT,
    ARDY,
    BASE,
    CHAT,
    JOBS,
    MOTION,
    PLAYBACK,
    STT,
    STT_BATCH,
    TTS,
    Interface,
)


class ServerType(str, Enum):
    CHAT = "chat"
    TTS = "tts"
    STT = "stt"
    AMT = "amt"
    STT_BATCH = "stt-batch"


class Backend(str, Enum):
    # chat backends
    TRANSFORMERS = "transformers"
    VLLM = "vllm"
    VLLM_MLX = "vllm_mlx"
    MLX_LM = "mlx_lm"
    # TTS backends
    MLX_AUDIO = "mlx_audio"
    POCKET_TTS = "pocket_tts"
    VLLM_OMNI = "vllm_omni"
    SINE = "sine"
    # STT backends
    VOXTRAL = "voxtral"
    # AMT backends
    STUB = "stub"
    DETTATO = "dettato"
    MUSCRIPTOR = "muscriptor"
    PARAKEET = "parakeet"


@dataclass
class BackendEntry:
    name: str  # Python library name / import name
    servers: list[ServerType]
    platforms: list[str]  # platform.system() values: "Darwin", "Linux"


BACKENDS: dict[Backend, BackendEntry] = {
    Backend.TRANSFORMERS: BackendEntry(
        name="transformers",
        servers=[ServerType.CHAT],
        platforms=["Darwin", "Linux"],
    ),
    Backend.VLLM: BackendEntry(
        name="vllm",
        servers=[ServerType.CHAT],
        platforms=["Linux"],
    ),
    Backend.VLLM_MLX: BackendEntry(
        name="vllm_mlx",
        servers=[ServerType.CHAT],
        platforms=["Darwin"],
    ),
    Backend.MLX_LM: BackendEntry(
        name="mlx_lm",
        servers=[ServerType.CHAT],
        platforms=["Darwin"],
    ),
    Backend.MLX_AUDIO: BackendEntry(
        name="mlx_audio",
        servers=[ServerType.TTS],
        platforms=["Darwin"],
    ),
    Backend.POCKET_TTS: BackendEntry(
        name="pocket_tts",
        servers=[ServerType.TTS],
        platforms=["Darwin", "Linux"],
    ),
    Backend.VLLM_OMNI: BackendEntry(
        name="vllm_omni",
        servers=[ServerType.TTS],
        platforms=["Linux"],
    ),
    Backend.SINE: BackendEntry(
        name="sine",
        servers=[ServerType.TTS],
        platforms=["Darwin", "Linux"],
    ),
    Backend.VOXTRAL: BackendEntry(
        name="voxtral",
        servers=[ServerType.STT],
        platforms=["Darwin"],
    ),
    Backend.STUB: BackendEntry(
        name="stub",
        servers=[ServerType.AMT, ServerType.STT_BATCH],
        platforms=["Darwin", "Linux"],
    ),
    Backend.DETTATO: BackendEntry(
        name="dettato",
        servers=[ServerType.AMT],
        platforms=["Darwin", "Linux"],
    ),
    Backend.MUSCRIPTOR: BackendEntry(
        name="muscriptor",
        servers=[ServerType.AMT],
        platforms=["Darwin", "Linux"],
    ),
    Backend.PARAKEET: BackendEntry(
        name="parakeet_mlx",
        servers=[ServerType.STT_BATCH],
        platforms=["Darwin"],
    ),
}


@dataclass
class ModelEntry:
    hub_id: str
    servers: list[ServerType]
    backends: list[Backend]
    default: bool = False
    description: str = ""


REGISTRY: list[ModelEntry] = [
    ModelEntry(
        hub_id="mlx-community/Qwen3.5-2B-OptiQ-4bit",
        servers=[ServerType.CHAT],
        backends=[Backend.MLX_LM],
        default=True,
        description="Qwen3.5 2B (4-bit) — default MLX chat model",
    ),
    ModelEntry(
        hub_id="Qwen/Qwen3.5-0.8B",
        servers=[ServerType.CHAT],
        backends=[Backend.TRANSFORMERS, Backend.VLLM],
        default=True,
        description="Qwen3.5 0.8B — default chat model",
    ),
    ModelEntry(
        hub_id="Qwen/Qwen3-0.6B",
        servers=[ServerType.CHAT],
        backends=[Backend.TRANSFORMERS, Backend.VLLM],
        default=True,
        description="Qwen3 0.6B",
    ),
    ModelEntry(
        hub_id="HuggingFaceTB/SmolLM-360M-Instruct",
        servers=[ServerType.CHAT],
        backends=[Backend.TRANSFORMERS, Backend.VLLM],
        default=True,
        description="SmolLM 360M-Instruct",
    ),
    ModelEntry(
        hub_id="mlx-community/Voxtral-Mini-4B-Realtime-6bit",
        servers=[ServerType.STT],
        backends=[Backend.VOXTRAL],
        default=True,
        description="Voxtral Mini 4B Realtime (6-bit) — default STT model",
    ),
    ModelEntry(
        hub_id="kobimusic/dettato",
        servers=[ServerType.AMT],
        backends=[Backend.DETTATO],
        default=True,
        description="Dettato: multi-instrument audio-to-MIDI with drums — default AMT model [Apache-2.0]",
    ),
    ModelEntry(
        hub_id="MuScriptor/muscriptor-small",
        servers=[ServerType.AMT],
        backends=[Backend.MUSCRIPTOR],
        description="MuScriptor small (103M), model 'small' [MIT code, CC BY-NC 4.0 weights]",
    ),
    ModelEntry(
        hub_id="MuScriptor/muscriptor-medium",
        servers=[ServerType.AMT],
        backends=[Backend.MUSCRIPTOR],
        default=True,
        description="MuScriptor medium (307M), model 'medium' — default MuScriptor model [MIT code, CC BY-NC 4.0 weights]",
    ),
    ModelEntry(
        hub_id="MuScriptor/muscriptor-large",
        servers=[ServerType.AMT],
        backends=[Backend.MUSCRIPTOR],
        description="MuScriptor large (1.4B), model 'large' [MIT code, CC BY-NC 4.0 weights]",
    ),
    ModelEntry(
        hub_id="mlx-community/parakeet-tdt-0.6b-v3",
        servers=[ServerType.STT_BATCH],
        backends=[Backend.PARAKEET],
        default=True,
        description="Parakeet TDT 0.6B v3: 25 European languages, default STT-batch model on macOS [CC-BY-4.0, credit NVIDIA]",
    ),
    ModelEntry(
        hub_id="mlx-community/parakeet-tdt-0.6b-v2",
        servers=[ServerType.STT_BATCH],
        backends=[Backend.PARAKEET],
        description="Parakeet TDT 0.6B v2: English only [CC-BY-4.0, credit NVIDIA]",
    ),
]


def _tts_entries() -> list[ModelEntry]:
    """TTS models come from the TTS catalogue, so the two never drift."""
    from named_pipes.tts.catalog import DEFAULT_MODEL, list_models

    return [
        ModelEntry(
            hub_id=p.hub_id,
            servers=[ServerType.TTS],
            backends=[Backend(p.backend)],
            default=p.alias == DEFAULT_MODEL,
            description=f"{p.description} [{p.license}]",
        )
        for p in list_models()
    ]


REGISTRY.extend(_tts_entries())


INTERFACES: dict[str, Interface] = {
    iface.name: iface
    for iface in [BASE, CHAT, TTS, STT, ARDY, MOTION, PLAYBACK, JOBS, AMT, STT_BATCH]
}


def models_for(server: ServerType) -> list[ModelEntry]:
    """Return all registry entries compatible with *server*."""
    return [m for m in REGISTRY if server in m.servers]


def default_for(server: ServerType) -> ModelEntry | None:
    """Return the default model for *server*, or None if not set."""
    return next((m for m in REGISTRY if server in m.servers and m.default), None)


def models_for_backend(server: ServerType, backend: Backend) -> list[ModelEntry]:
    """Return all registry entries compatible with *server* and *backend*."""
    return [m for m in REGISTRY if server in m.servers and backend in m.backends]


def default_for_backend(server: ServerType, backend: Backend) -> ModelEntry | None:
    """Return the default model for *server*/*backend*, falling back to first match."""
    entries = models_for_backend(server, backend)
    return next((m for m in entries if m.default), entries[0] if entries else None)
