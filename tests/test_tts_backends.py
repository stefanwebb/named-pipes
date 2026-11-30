"""Catalogue and backend tests (CI-runnable, no models or audio devices)."""

import threading

import numpy as np
import pytest

from named_pipes.registry import ServerType, default_for, models_for
from named_pipes.tts.backends import create_backend
from named_pipes.tts.backends.base import SynthesisRequest
from named_pipes.tts.backends.mlx_audio import MlxAudioBackend
from named_pipes.tts.catalog import CATALOG, resolve_model
from named_pipes.tts.server import TTSConfig


@pytest.fixture(autouse=True)
def _tmp_voice_cache(tmp_path, monkeypatch):
    monkeypatch.setattr("named_pipes.tts.backends.base.VOICE_CACHE_DIR", tmp_path)


# --- catalogue ---------------------------------------------------------------


def test_aliases_are_unique_and_resolve():
    aliases = [p.alias for p in CATALOG]
    assert len(aliases) == len(set(aliases))
    for p in CATALOG:
        assert resolve_model(p.alias) is p
        assert resolve_model(p.hub_id) is p


def test_report_models_are_in_catalogue():
    for alias in (
        "kokoro",
        "phonon",
        "pocket",
        "qwen3-tts",
        "voxtral",
        "drama3",
        "breeze",
        "ming-tiny",
        "vibevoice-rt",
        "moss-nano",
        "chatterbox",
        "vllm-omni",
    ):
        assert resolve_model(alias).alias == alias


def test_unknown_hub_id_gets_generic_mlx_profile():
    p = resolve_model("someone/new-tts-model")
    assert p.backend == "mlx_audio" and p.hub_id == "someone/new-tts-model"


def test_legacy_kokoro_ids_keep_kokoro_settings():
    p = resolve_model("mlx-community/Kokoro-82M-4bit")
    assert p.hub_id == "mlx-community/Kokoro-82M-4bit"
    assert p.lang_kwarg == "lang_code" and p.default_voice == "af_heart"


def test_lang_mapping():
    kokoro = resolve_model("kokoro")
    assert kokoro.resolve_lang(None) == "a"
    assert kokoro.resolve_lang("en-GB") == "b"
    assert kokoro.resolve_lang("fr") == "f"
    qwen = resolve_model("qwen3-tts")
    assert qwen.resolve_lang("de") == "German"
    assert qwen.resolve_lang(None) == "auto"


def test_registry_lists_tts_models_from_catalogue():
    hub_ids = {m.hub_id for m in models_for(ServerType.TTS)}
    assert "gradium/phonon-31m-en" in hub_ids
    assert default_for(ServerType.TTS).hub_id == resolve_model("kokoro").hub_id


def test_legacy_model_id_config_still_works():
    cfg = TTSConfig(model_id="mlx-community/Kokoro-82M-bf16", voice="")
    assert cfg.model == "mlx-community/Kokoro-82M-bf16"
    assert cfg.voice is None


# --- mlx-audio backend (with a stand-in model) -------------------------------


class _Result:
    def __init__(self, audio, sr):
        self.audio = audio
        self.sample_rate = sr


class _FakeMlxModel:
    sample_rate = 24_000

    def __init__(self):
        self.calls = []

    def generate(self, text, **kwargs):
        self.calls.append((text, kwargs))
        for _ in range(3):
            yield _Result(np.ones((1, 240), dtype=np.float32), 24_000)


def _mlx_backend(alias, **options):
    b = MlxAudioBackend(resolve_model(alias), options)
    b._model = _FakeMlxModel()
    return b


def test_kokoro_kwargs():
    b = _mlx_backend("kokoro")
    kw = b.build_kwargs(SynthesisRequest(text="hi", lang="en-gb", speed=1.2))
    assert kw == {"voice": "af_heart", "lang_code": "b", "speed": 1.2}


def test_streaming_model_kwargs():
    b = _mlx_backend("qwen3-tts", streaming_interval=0.3)
    kw = b.build_kwargs(SynthesisRequest(text="hi", voice="Ryan", lang="ja"))
    assert kw["voice"] == "Ryan" and kw["lang_code"] == "Japanese"
    assert kw["stream"] is True and kw["streaming_interval"] == 0.3


def test_cloned_voice_maps_to_ref_audio(tmp_path):
    wav = tmp_path / "me.wav"
    wav.write_bytes(b"RIFF")
    b = _mlx_backend("qwen3-tts-clone")
    with pytest.raises(ValueError):
        b.clone_voice("me", str(wav))  # transcript required
    b.clone_voice("me", str(wav), "hello there")
    kw = b.build_kwargs(SynthesisRequest(text="hi", voice="me"))
    assert kw["ref_audio"] == str(wav) and kw["ref_text"] == "hello there"
    assert "voice" not in kw
    assert any(v.id == "me" and v.cloned for v in b.voices())


def test_ming_tiny_clone_adds_task(tmp_path):
    wav = tmp_path / "me.wav"
    wav.write_bytes(b"RIFF")
    b = _mlx_backend("ming-tiny")
    b.clone_voice("me", str(wav), "transcript")
    kw = b.build_kwargs(SynthesisRequest(text="hi", voice="me", lang="fr"))
    assert kw["task"] == "clone" and kw["lang_code"] == "fr"
    assert "voice" not in kw


def test_phonon_clones_from_voice_file(tmp_path):
    f = tmp_path / "v.safetensors"
    f.write_bytes(b"x")
    b = _mlx_backend("phonon")
    b.clone_voice("narrator", str(f))
    assert b.build_kwargs(SynthesisRequest(text="x", voice="narrator"))["voice"] == str(
        f
    )


def test_model_without_cloning_refuses(tmp_path):
    wav = tmp_path / "me.wav"
    wav.write_bytes(b"RIFF")
    with pytest.raises(NotImplementedError):
        _mlx_backend("voxtral").clone_voice("me", str(wav))


def test_reference_only_model_needs_a_cloned_voice():
    b = _mlx_backend("moss-nano")
    with pytest.raises(ValueError):
        list(b.synthesize(SynthesisRequest(text="hi"), threading.Event()))


def test_synthesize_yields_mono_float32_and_stops_on_cancel():
    b = _mlx_backend("kokoro")
    chunks = list(b.synthesize(SynthesisRequest(text="hi"), threading.Event()))
    assert len(chunks) == 3
    assert chunks[0].pcm.dtype == np.float32 and chunks[0].pcm.ndim == 1
    cancel = threading.Event()
    cancel.set()
    assert list(b.synthesize(SynthesisRequest(text="hi"), cancel)) == []


def test_create_backend_dispatch():
    assert create_backend(resolve_model("sine")).name == "sine"
    assert create_backend(resolve_model("kokoro")).name == "mlx_audio"
    assert create_backend(resolve_model("pocket")).name == "pocket_tts"
    assert create_backend(resolve_model("vllm-omni")).name == "vllm_omni"
