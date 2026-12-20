"""
© 2025–2026, Stefan Webb. Some Rights Reserved.

Except where otherwise noted, this work is licensed under a
Creative Commons Attribution-ShareAlike 4.0 International License
https://creativecommons.org/licenses/by-sa/4.0/deed.en

TTS model catalogue.

Each :class:`ModelProfile` says which backend runs a model and how to call
it: the keyword its ``generate()`` uses for the voice and the language, how
language codes map onto that keyword, whether it can stream audio, how voice
cloning works, and what licence the weights carry.

This module is pure data: it imports nothing heavy, so the TUI, the CLI and
the registry can read it on any platform.

Which models there are, their repositories, pinned revisions and licences is
in the model registry (``named_pipes/models.toml``): a profile here is used
only for a model listed there, under the same alias.

Look a model up with :func:`resolve_model`, which accepts a short alias
(``"phonon"``), an exact Hugging Face id, or any other Hugging Face id (which
falls back to a generic mlx-audio profile). ``TTSConfig`` lets that last
kind through only with ``allow_unvetted``.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

from named_pipes import models
from named_pipes.errors import RegistryError

#: Where the model registry lists the TTS models.
SERVER = "tts"
SLOT = "model"

# Backend identifiers (see named_pipes.tts.backends).
MLX_AUDIO = "mlx_audio"
POCKET_TTS = "pocket_tts"
VLLM_OMNI = "vllm_omni"
SINE = "sine"

# How a model clones a voice from a reference.
CLONE_NONE = None
CLONE_REF_AUDIO = "ref_audio"  # generate(ref_audio=wav)
CLONE_REF_AUDIO_TEXT = "ref_audio+text"  # generate(ref_audio=wav, ref_text=transcript)
CLONE_VOICE_FILE = "voice_file"  # generate(voice="path/to/voice.safetensors")
CLONE_STATE = "state"  # backend computes and caches a speaker state

# Commercial-use summary for the weights' licence.
COMMERCIAL_YES = "yes"
COMMERCIAL_NO = "no"
COMMERCIAL_RESTRICTED = "restricted"


@dataclass(frozen=True)
class ModelProfile:
    """How to load and call one TTS model."""

    alias: str
    #: The repository, backend, description and licence come from the model
    #: registry (``models.toml``) when the catalogue is built.
    hub_id: str = ""
    backend: str = MLX_AUDIO
    description: str = ""
    license: str = "see model card"
    commercial: str = COMMERCIAL_YES
    languages: tuple[str, ...] = ("en",)
    default_voice: str | None = None
    voices: tuple[str, ...] = ()
    voice_kwarg: str | None = "voice"
    lang_kwarg: str | None = None
    lang_map: dict[str, str] = field(default_factory=dict)
    default_lang: str | None = None
    supports_speed: bool = False
    streams: bool = False
    streaming_interval: float = 0.5
    clone: str | None = CLONE_NONE
    requires_reference: bool = False
    clone_kwargs: dict = field(default_factory=dict)  # extra keywords when cloning
    normalizes_text: bool = False
    device: str = "gpu"
    sample_rate: int = 24_000
    generate_kwargs: dict = field(default_factory=dict)

    def resolve_lang(self, lang: str | None) -> str | None:
        """Map a user language code (``"en"``, ``"en-GB"``, ``"English"``)
        onto the value this model's ``lang_kwarg`` expects."""
        if lang is None or lang == "":
            lang = self.default_lang
        if lang is None:
            return None
        key = lang.strip().lower()
        if key in self.lang_map:
            return self.lang_map[key]
        base = key.split("-")[0].split("_")[0]
        return self.lang_map.get(base, lang)

    def to_dict(self) -> dict:
        return {
            "alias": self.alias,
            "hub_id": self.hub_id,
            "backend": self.backend,
            "description": self.description,
            "license": self.license,
            "commercial": self.commercial,
            "languages": list(self.languages),
            "default_voice": self.default_voice,
            "voices": list(self.voices),
            "streams": self.streams,
            "clone": self.clone,
            "device": self.device,
            "sample_rate": self.sample_rate,
        }


_KOKORO_LANGS = {
    "en": "a",
    "en-us": "a",
    "a": "a",
    "american": "a",
    "en-gb": "b",
    "b": "b",
    "british": "b",
    "es": "e",
    "fr": "f",
    "hi": "h",
    "it": "i",
    "ja": "j",
    "pt": "p",
    "pt-br": "p",
    "zh": "z",
}

_QWEN3_LANGS = {
    "auto": "auto",
    "en": "English",
    "zh": "Chinese",
    "ja": "Japanese",
    "ko": "Korean",
    "de": "German",
    "fr": "French",
    "ru": "Russian",
    "pt": "Portuguese",
    "es": "Spanish",
    "it": "Italian",
}

_POCKET_VOICES = (
    "alba",
    "marius",
    "javert",
    "jean",
    "fantine",
    "cosette",
    "eponine",
    "azelma",
)

_POCKET_LANGS = {
    "en": "english",
    "fr": "french_24l",
    "de": "german_24l",
    "pt": "portuguese_24l",
    "it": "italian_24l",
    "es": "spanish_24l",
    "nl": "dutch_24l",
}

_MING_LANGS = {k: k for k in ("en", "zh", "de", "es", "fr", "ko", "ja")}


_PROFILES: tuple[ModelProfile, ...] = (
    # --- On-device tier -----------------------------------------------------
    ModelProfile(
        alias="kokoro",
        languages=("en", "en-gb", "es", "fr", "hi", "it", "ja", "pt", "zh"),
        default_voice="af_heart",
        voices=(
            "af_heart",
            "af_bella",
            "af_nicole",
            "af_sarah",
            "af_sky",
            "am_adam",
            "am_michael",
            "bf_emma",
            "bf_isabella",
            "bm_george",
            "bm_lewis",
        ),
        lang_kwarg="lang_code",
        lang_map=_KOKORO_LANGS,
        default_lang="en",
        supports_speed=True,
    ),
    ModelProfile(
        alias="phonon",
        default_voice=None,
        voices=("default",),
        streams=True,
        streaming_interval=0.24,
        clone=CLONE_VOICE_FILE,
        normalizes_text=True,
    ),
    ModelProfile(
        alias="phonon-40m-multilingual",
        languages=("en", "fr", "de", "es", "pt"),
        voices=("default",),
        streams=True,
        streaming_interval=0.24,
        clone=CLONE_VOICE_FILE,
        normalizes_text=True,
    ),
    ModelProfile(
        alias="pocket",
        languages=tuple(_POCKET_LANGS),
        default_voice="alba",
        voices=_POCKET_VOICES,
        voice_kwarg=None,
        lang_map=_POCKET_LANGS,
        default_lang="en",
        streams=True,
        clone=CLONE_STATE,
        device="cpu",
    ),
    ModelProfile(
        alias="pocket-mlx",
        default_voice="alba",
        voices=_POCKET_VOICES,
        streams=True,
        streaming_interval=0.24,
        clone=CLONE_REF_AUDIO,
    ),
    ModelProfile(
        alias="moss-nano",
        languages=(
            [
                "zh",
                "en",
                "de",
                "es",
                "fr",
                "ja",
                "it",
                "he",
                "ko",
                "ru",
                "fa",
                "ar",
                "pl",
                "pt",
                "cs",
                "da",
                "sv",
                "hu",
                "el",
                "tr",
            ]
        ),
        voice_kwarg=None,
        clone=CLONE_REF_AUDIO_TEXT,
        requires_reference=True,
    ),
    # --- Streaming tier -----------------------------------------------------
    ModelProfile(
        alias="qwen3-tts",
        languages=tuple(k for k in _QWEN3_LANGS if k != "auto"),
        default_voice="Vivian",
        voices=(
            "Vivian",
            "Serena",
            "Chelsie",
            "Ethan",
            "Ryan",
            "Aiden",
            "Eric",
            "Dylan",
        ),
        lang_kwarg="lang_code",
        lang_map=_QWEN3_LANGS,
        default_lang="auto",
        supports_speed=True,
        streams=True,
        streaming_interval=0.48,
    ),
    ModelProfile(
        alias="qwen3-tts-clone",
        languages=tuple(k for k in _QWEN3_LANGS if k != "auto"),
        default_voice="Chelsie",
        voices=("Chelsie", "Ethan"),
        lang_kwarg="lang_code",
        lang_map=_QWEN3_LANGS,
        default_lang="auto",
        supports_speed=True,
        streams=True,
        streaming_interval=0.48,
        clone=CLONE_REF_AUDIO_TEXT,
    ),
    ModelProfile(
        alias="vibevoice-rt",
        default_voice="en-Emma_woman",
        voices=("en-Emma_woman", "en-Carter_man", "en-Davis_man"),
        streams=True,
        streaming_interval=0.4,
    ),
    ModelProfile(
        alias="ming-0.5b",
        languages=tuple(_MING_LANGS),
        lang_kwarg="lang_code",
        lang_map=_MING_LANGS,
        default_lang="en",
        clone=CLONE_REF_AUDIO_TEXT,
        sample_rate=44_100,
    ),
    ModelProfile(
        alias="chatterbox",
        languages=("en", "fr", "de", "es", "it", "pt", "nl", "pl", "ja", "zh"),
        voice_kwarg=None,
        lang_kwarg="lang_code",
        default_lang="en",
        streams=True,
        clone=CLONE_REF_AUDIO,
    ),
    # --- Quality tier (large; most are licence-restricted) -----------------
    ModelProfile(
        alias="ming-tiny",
        languages=tuple(_MING_LANGS),
        default_voice="US_James",
        voices=("US_James", "灵小柔", "灵楷"),
        lang_kwarg="lang_code",
        lang_map=_MING_LANGS,
        default_lang="en",
        clone=CLONE_REF_AUDIO_TEXT,
        clone_kwargs={"task": "clone"},
        sample_rate=44_100,
    ),
    ModelProfile(
        alias="voxtral",
        languages=("en", "fr", "es", "de", "it", "pt", "nl", "ar", "hi"),
        default_voice="casual_male",
        voices=("casual_male", "casual_female", "cheerful_female", "fr_female"),
        streams=True,
        streaming_interval=0.5,
    ),
    ModelProfile(
        alias="breeze",
        languages=("en", "zh"),
        streams=True,
        streaming_interval=0.5,
        clone=CLONE_REF_AUDIO_TEXT,
    ),
    ModelProfile(
        alias="drama3",
        languages=("en", "zh", "ja", "ko", "fr", "de", "es"),
        voice_kwarg=None,
        supports_speed=True,
        streams=True,
        streaming_interval=0.32,
        clone=CLONE_REF_AUDIO_TEXT,
        sample_rate=44_100,
    ),
    # --- Linux / CUDA -----------------------------------------------------
    ModelProfile(
        alias="vllm-omni",
        default_voice="Vivian",
        streams=True,
        device="cuda",
    ),
    # --- Testing ------------------------------------------------------------
    ModelProfile(
        alias="sine",
        default_voice="mid",
        voices=("low", "mid", "high"),
        supports_speed=True,
        streams=True,
        clone=CLONE_REF_AUDIO,
        device="cpu",
    ),
)


def _identified(profile: ModelProfile) -> ModelProfile:
    """*profile* with what the model registry says the model is.

    The registry (``models.toml``) holds the repository, the backend, the
    licence and the description of every model; this module holds only how
    to call it.
    """
    entry = models.get(SERVER, SLOT, profile.alias)
    return replace(
        profile,
        hub_id=entry.model or profile.alias,
        backend=entry.backends[0] if entry.backends else MLX_AUDIO,
        description=entry.description,
        license=entry.license or "see model card",
        commercial=entry.commercial or COMMERCIAL_YES,
    )


def _catalog() -> tuple[ModelProfile, ...]:
    listed = [e.alias for e in models.entries(SERVER, SLOT)]
    known = {p.alias for p in _PROFILES}
    missing = [alias for alias in listed if alias not in known]
    if missing:
        raise RegistryError(
            f"the model registry lists TTS models this catalogue cannot call: "
            f"{', '.join(missing)}; add a ModelProfile for each"
        )
    # A profile the registry does not list is not offered.
    return tuple(_identified(p) for p in _PROFILES if p.alias in listed)


CATALOG: tuple[ModelProfile, ...] = _catalog()

_default = models.default(SERVER, SLOT)
DEFAULT_MODEL = _default.alias if _default is not None else "kokoro"


_BY_ALIAS = {p.alias: p for p in CATALOG}
_BY_HUB_ID = {p.hub_id.lower(): p for p in CATALOG}

# Legacy ids that map to a catalogue entry (older configs used other quants).
_LEGACY_IDS = {
    "mlx-community/kokoro-82m-4bit": "kokoro",
    "mlx-community/kokoro-82m-6bit": "kokoro",
    "mlx-community/kokoro-82m-8bit": "kokoro",
}


def resolve_model(model: str | None) -> ModelProfile:
    """Return the profile for *model*: an alias, a known Hugging Face id, or
    any other Hugging Face id (run through mlx-audio with generic settings)."""
    if not model:
        model = DEFAULT_MODEL
    key = model.strip()
    if key in _BY_ALIAS:
        return _BY_ALIAS[key]
    lowered = key.lower()
    if lowered in _BY_HUB_ID:
        return _BY_HUB_ID[lowered]
    if lowered in _LEGACY_IDS:
        return replace(_BY_ALIAS[_LEGACY_IDS[lowered]], hub_id=key)
    if "kokoro" in lowered:
        return replace(_BY_ALIAS["kokoro"], alias=key, hub_id=key)
    # Unknown model: let mlx-audio's own loader detect the architecture.
    return ModelProfile(
        alias=key,
        hub_id=key,
        description=f"{key} (generic mlx-audio settings)",
    )


def list_models() -> list[ModelProfile]:
    return list(CATALOG)
