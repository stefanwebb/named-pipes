"""
© 2025–2026, Stefan Webb. Some Rights Reserved.

Except where otherwise noted, this work is licensed under a
Creative Commons Attribution-ShareAlike 4.0 International License
https://creativecommons.org/licenses/by-sa/4.0/deed.en

Server types, backends and interfaces, and the models of each server type.

The models come from the model registry, ``models.toml`` (see
``named_pipes.models``), which is the list every server checks a config
against. ``REGISTRY`` is the same data in the shape the dashboard uses.
"""

# TODO: Make chat.server.Backend enum derive from registry

from dataclasses import dataclass
from enum import Enum

from named_pipes import models
from named_pipes.interfaces import (
    AMT,
    ARDY,
    BASE,
    CHAT,
    JOBS,
    MODELS,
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
        servers=[ServerType.TTS, ServerType.STT_BATCH],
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
        name="parakeet",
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


def _hub_id(entry: models.Entry) -> str | None:
    """The repository an entry's weights are in, else the name it loads."""
    if entry.revision or not entry.repos:
        return entry.model
    return next(iter(entry.repos))


def _registry() -> list[ModelEntry]:
    """The models of the model registry (``models.toml``), in this module's shape.

    One row per model a server loads as a whole: its ``model`` slot, and for
    the STT server its default recognizer. ``named_pipes.models`` has every
    entry, with pinned revisions and vetting status.
    """
    rows: list[ModelEntry] = []
    for server in ServerType:
        if server is ServerType.STT:
            listed = [e for e in models.entries("stt", "asr") if e.default]
        else:
            listed = models.entries(server.value, "model")
        for entry in listed:
            hub_id = _hub_id(entry)
            if hub_id is None:
                continue  # a stub: nothing to list
            backends = (
                [Backend.VOXTRAL]
                if server is ServerType.STT
                else [Backend(b) for b in entry.backends]
            )
            rows.append(
                ModelEntry(
                    hub_id=hub_id,
                    servers=[server],
                    backends=backends,
                    default=any(entry.is_default(b.value) for b in backends)
                    if server is not ServerType.STT
                    else True,
                    description=f"{entry.description} [{entry.license}]",
                )
            )
    return rows


REGISTRY: list[ModelEntry] = _registry()


INTERFACES: dict[str, Interface] = {
    iface.name: iface
    for iface in [
        BASE,
        CHAT,
        TTS,
        STT,
        ARDY,
        MOTION,
        PLAYBACK,
        JOBS,
        MODELS,
        AMT,
        STT_BATCH,
    ]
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
