"""
© 2025–2026, Stefan Webb. Some Rights Reserved.

Except where otherwise noted, this work is licensed under a
Creative Commons Attribution-ShareAlike 4.0 International License
https://creativecommons.org/licenses/by-sa/4.0/deed.en

The model registry (``named_pipes/models.toml``, read by ``named_pipes.models``):
how the file is read and checked, how an entry's status is worked out, that a
server's config refuses what the registry does not list, and that a listed
model is downloaded at the revision the registry pins.

No test here loads a model: whether a model is any good is the vetting
suite's business (``vetting/``), which needs the weights and runs by hand.
"""

import importlib.util
import itertools
import os
import sys
import types

import pydantic
import pytest

from named_pipes import installed as on_disk
from named_pipes import models
from named_pipes.app import cli
from named_pipes.errors import RegistryError, UnlistedModelError
from named_pipes.tools.client import ToolClient

A = "a" * 40
B = "b" * 40
C = "c" * 64  # a SHA-256
#: One file of the entry ``tts.model.x``, saved at ``{path}``.
DOWNLOAD = (
    "[[tts.model.x.downloads]]\n"
    'url = "https://example.org/b.onnx"\n'
    f'sha256 = "{C}"\n'
    'path = "{path}"\n'
)

_names = itertools.count()


def registry(body: str) -> dict[str, models.Entry]:
    return models.parse("schema = 1\n" + body, "test.toml")


@pytest.fixture
def custom(tmp_path, monkeypatch):
    """``custom(body)``: use a registry file of our own for the rest of the test."""

    def use(body: str) -> None:
        path = tmp_path / "models.toml"
        path.write_text("schema = 1\n" + body)
        monkeypatch.setenv(models.REGISTRY_ENV, str(path))
        models.reload()

    yield use
    monkeypatch.delenv(models.REGISTRY_ENV, raising=False)
    models.reload()


# ---------------------------------------------------------------------------
# Reading the file
# ---------------------------------------------------------------------------


def test_an_entry_is_server_slot_alias():
    found = registry(
        f'[tts.model.kokoro]\nmodel = "org/kokoro"\nsource = "hub"\nrevision = "{A}"\n'
        'backend = "mlx_audio"\nlicense = "Apache-2.0"\ndefault = true\n'
    )
    entry = found["tts.model.kokoro"]
    assert (entry.server, entry.slot, entry.alias) == ("tts", "model", "kokoro")
    assert entry.key == "tts.model.kokoro"
    assert entry.backends == ("mlx_audio",)  # `backend` is a one-item `backends`
    assert entry.pinned == {"org/kokoro": A}


@pytest.mark.parametrize(
    "body, complaint",
    [
        ('[tts.model.x]\nsource = "hub"\nmodel = "org/x"\n', "pins no revision"),
        (
            '[tts.model.x]\nsource = "hub"\nmodel = "org/x"\nrevision = "main"\n',
            "not a full commit id",
        ),
        (
            f'[tts.model.x]\nsource = "none"\nrevision = "{A}"\n',
            "its source is 'none'",
        ),
        ('[tts.model.x]\nsource = "none"\nstatus = "vetted"\n', "worked out"),
        ('[tts.model.x]\nsource = "none"\ncolour = "red"\n', "colour"),
        ('[tts.model.x]\nsource = "carrier pigeon"\n', "source"),
        (
            (
                '[tts.model.x]\nsource = "none"\n\n[tts.model.x.vetted]\n'
                'date = "2026-12-20"\nversion = "1"\nmachine = "m"\n'
            ),
            "no weights to vet",
        ),
        (
            (
                f'[tts.model.x]\nsource = "hub"\nmodel = "org/x"\nrevision = "{A}"\n'
                f'[stt.asr.y]\nsource = "hub"\nmodel = "org/x"\nrevision = "{B}"\n'
            ),
            "pinned to two revisions",
        ),
        (
            (
                '[tts.model.x]\nsource = "none"\ndefault = true\n'
                '[tts.model.y]\nsource = "none"\ndefault = true\n'
            ),
            "both the default",
        ),
        ('[tts.model.x]\nsource = "none"\nbackend = "a"\nbackends = ["b"]\n', "both"),
        ("[tts]\nmodel = 3\n", "must be a table"),
        (
            '[tts.model.x]\nsource = "none"\n' + DOWNLOAD.format(path="a/b.onnx"),
            "only a url source",
        ),
        (
            '[tts.model.x]\nsource = "url"\n'
            + DOWNLOAD.format(path="a/b.onnx").replace("https://", "http://"),
            "not https",
        ),
        (
            '[tts.model.x]\nsource = "url"\n'
            + DOWNLOAD.format(path="a/b.onnx").replace(C, "abc123"),
            "not 64 hex digits",
        ),
        (
            '[tts.model.x]\nsource = "url"\n' + DOWNLOAD.format(path="../b.onnx"),
            "not a path inside the download folder",
        ),
        (
            '[tts.model.x]\nsource = "url"\n' + DOWNLOAD.format(path="/abs/b.onnx"),
            "not a path inside the download folder",
        ),
        (
            '[tts.model.x]\nsource = "url"\n'
            + DOWNLOAD.format(path="a/b.onnx")
            + '[tts.model.y]\nsource = "url"\n'
            + DOWNLOAD.format(path="a/b.onnx")
            .replace("model.x", "model.y")
            .replace("example.org", "example.com"),
            "save different files",
        ),
    ],
)
def test_a_malformed_registry_is_refused(body, complaint):
    with pytest.raises(RegistryError) as info:
        registry(body)
    assert complaint in str(info.value)
    assert "test.toml" in str(info.value)


def test_the_schema_version_is_checked():
    with pytest.raises(RegistryError, match="schema"):
        models.parse('[tts.model.x]\nsource = "none"\n')
    with pytest.raises(RegistryError):
        models.parse("schema = 1\n[tts.model.x\n")  # not TOML


def test_one_default_per_backend_is_allowed():
    found = registry(
        '[chat.model.a]\nsource = "none"\nbackend = "mlx"\ndefault = true\n'
        '[chat.model.b]\nsource = "none"\nbackends = ["mlx", "vllm"]\n'
        'default = ["vllm"]\n'
    )
    assert found["chat.model.a"].is_default("mlx")
    assert found["chat.model.b"].is_default("vllm")
    assert not found["chat.model.b"].is_default("mlx")


# ---------------------------------------------------------------------------
# Status: worked out, never written
# ---------------------------------------------------------------------------

HUB = f'[tts.model.x]\nmodel = "org/x"\nsource = "hub"\nrevision = "{A}"\n'


def evidence(revision: str) -> str:
    return (
        f'\n[tts.model.x.vetted]\nrevision = "{revision}"\ndate = "2026-12-20"\n'
        'version = "0.11.0"\nmachine = "M4, 16 GB"\nrtf = 0.05\n'
    )


def test_a_listed_model_is_experimental_until_it_has_evidence():
    entry = registry(HUB)["tts.model.x"]
    assert entry.status == "experimental"
    assert "has not been vetted" in entry.notice()


def test_evidence_for_the_pinned_revision_makes_it_vetted():
    entry = registry(HUB + evidence(A))["tts.model.x"]
    assert entry.status == "vetted"
    assert entry.notice() is None
    assert entry.vetted.rtf == 0.05  # measurements are kept as they are


def test_changing_the_pin_makes_it_experimental_again():
    # The evidence is for other weights than the ones now pinned.
    assert registry(HUB + evidence(B))["tts.model.x"].status == "experimental"


def test_a_model_without_weights_is_builtin():
    entry = registry('[tts.model.sine]\nsource = "none"\n')["tts.model.sine"]
    assert entry.status == "builtin"
    assert entry.notice() is None


def test_a_deprecated_model_says_what_to_use():
    entry = registry(HUB + 'deprecated = "use y instead"\n')["tts.model.x"]
    assert entry.status == "deprecated"
    assert "use y instead" in entry.notice()


def test_evidence_of_a_model_from_a_package_has_no_revision():
    found = registry(
        '[stt.vad.silero]\nsource = "package"\nmodel = "silero-vad 6.3"\n'
        '[stt.vad.silero.vetted]\ndate = "2026-12-20"\nversion = "1"\nmachine = "m"\n'
    )
    assert found["stt.vad.silero"].status == "vetted"


# ---------------------------------------------------------------------------
# Recording a vetting run in the file
# ---------------------------------------------------------------------------

FILE = (
    "# The registry.\n\nschema = 1\n\n# --- speech ---\n\n"
    f'[tts.model.x]\nmodel = "org/x"\nsource = "hub"\nrevision = "{A}"\n\n'
    "# --- recognizers ---\n\n"
    '[stt.asr."y.2"]\nmodel = "y"\nsource = "hub"\n\n'
    f'[stt.asr."y.2".repos]\n"org/y" = "{B}"\n\n'
    '[stt.vad.energy]\nsource = "none"\n'
)
RUN = {"date": "2026-12-20", "version": "0.11.0", "machine": "M4, 16 GB"}


@pytest.fixture
def registry_file(tmp_path):
    path = tmp_path / "models.toml"
    path.write_text(FILE)
    return path


def test_a_vetting_run_is_recorded_under_its_entry(registry_file):
    models.record_vetted(
        str(registry_file), "tts.model.x", {"revision": A, **RUN, "wer": 0.02}
    )
    text = registry_file.read_text()
    found = models.parse(text)
    assert found["tts.model.x"].status == "vetted"
    assert found["tts.model.x"].vetted.wer == 0.02
    assert found["stt.asr.y.2"].status == "experimental"  # nothing else changed
    # The block sits under its entry, before the next section's comment.
    assert text.index("[tts.model.x.vetted]") < text.index("# --- recognizers ---")
    assert "\n\n\n" not in text
    # Every line that was there still is; the block is all that is new (its
    # revision line reads the same as the entry's own).
    new = [line for line in text.splitlines() if line not in FILE.splitlines()]
    assert new == [
        "[tts.model.x.vetted]",
        'date = "2026-12-20"',
        'version = "0.11.0"',
        'machine = "M4, 16 GB"',
        "wer = 0.02",
    ]
    assert [line for line in FILE.splitlines() if line not in text.splitlines()] == []


def test_recording_again_replaces_the_block_and_nothing_else(registry_file):
    path = str(registry_file)
    models.record_vetted(path, "tts.model.x", {"revision": A, **RUN, "wer": 0.02})
    once = registry_file.read_text()
    models.record_vetted(path, "tts.model.x", {"revision": A, **RUN, "wer": 0.02})
    assert registry_file.read_text() == once
    models.record_vetted(path, "tts.model.x", {"revision": A, **RUN, "wer": 0.5})
    assert registry_file.read_text() == once.replace("wer = 0.02", "wer = 0.5")


def test_an_entry_with_a_table_of_its_own_and_the_last_entry(registry_file):
    path = str(registry_file)
    models.record_vetted(path, "stt.asr.y.2", {"repos": {"org/y": B}, **RUN})
    text = registry_file.read_text()
    assert models.parse(text)["stt.asr.y.2"].status == "vetted"
    # After the entry's own repos table, before the next entry.
    assert (
        text.index('[stt.asr."y.2".repos]')
        < text.index('[stt.asr."y.2".vetted]')
        < text.index("[stt.vad.energy]")
    )
    assert text.endswith('[stt.vad.energy]\nsource = "none"\n')


def test_the_block_goes_after_an_entrys_download_tables(tmp_path):
    path = tmp_path / "models.toml"
    path.write_text(
        'schema = 1\n\n[stt.denoiser.d]\nmodel = "d.onnx"\nsource = "url"\n\n'
        '[[stt.denoiser.d.downloads]]\nurl = "https://example.org/d.onnx"\n'
        f'sha256 = "{C}"\npath = "den/d.onnx"\n\n[stt.vad.energy]\nsource = "none"\n'
    )
    models.record_vetted(str(path), "stt.denoiser.d", RUN)
    text = path.read_text()
    assert models.parse(text)["stt.denoiser.d"].status == "vetted"
    assert (
        text.index("[[stt.denoiser.d.downloads]]")
        < text.index("[stt.denoiser.d.vetted]")
        < text.index("[stt.vad.energy]")
    )


def test_evidence_that_would_break_the_registry_is_not_written(registry_file):
    path = str(registry_file)
    with pytest.raises(RegistryError, match="no weights to vet"):
        models.record_vetted(path, "stt.vad.energy", RUN)
    with pytest.raises(RegistryError):
        models.record_vetted(path, "tts.model.x", {"revision": A})  # no date
    with pytest.raises(UnlistedModelError):
        models.record_vetted(path, "tts.model.nope", RUN)
    assert registry_file.read_text() == FILE


# ---------------------------------------------------------------------------
# Looking a config's model up
# ---------------------------------------------------------------------------

TWO = (
    f'[amt.model.dettato]\nmodel = "org/dettato"\nsource = "hub"\nrevision = "{A}"\n'
    'backend = "dettato"\ndefault = true\n'
    '[amt.model.big]\nmodel = "large"\nsource = "hub"\nbackend = "mus"\n'
    f'default = true\n[amt.model.big.repos]\n"org/mus-large" = "{B}"\n'
    '[amt.model.stub]\nsource = "none"\nbackend = "stub"\ndefault = true\n'
)


def test_a_model_is_named_by_alias_or_by_what_it_loads(custom):
    custom(TWO)
    assert models.resolve("amt", "model", "dettato").alias == "dettato"
    assert models.resolve("amt", "model", "ORG/Dettato").alias == "dettato"
    assert models.resolve("amt", "model", "large", backend="mus").alias == "big"
    # No name: the backend's default.
    assert models.resolve("amt", "model", None, backend="mus").alias == "big"
    assert models.resolve("amt", "model", None, backend="stub").alias == "stub"


def test_an_unlisted_model_is_refused_and_says_how_to_allow_it(custom):
    custom(TWO)
    with pytest.raises(UnlistedModelError) as info:
        models.resolve("amt", "model", "org/other", backend="dettato")
    message = str(info.value)
    assert "'org/other'" in message
    assert "listed: dettato" in message  # only what that backend loads
    assert "--allow-unvetted" in message
    # Another backend's model is not this backend's.
    with pytest.raises(UnlistedModelError):
        models.resolve("amt", "model", "large", backend="dettato")


def test_allow_unvetted_lets_an_unlisted_model_through(custom, monkeypatch):
    custom(TWO)
    assert models.resolve("amt", "model", "org/other", allow_unvetted=True) is None
    monkeypatch.setenv(models.ALLOW_UNVETTED_ENV, "1")
    assert models.resolve("amt", "model", "org/other") is None
    monkeypatch.setenv(models.ALLOW_UNVETTED_ENV, "0")
    with pytest.raises(UnlistedModelError):
        models.resolve("amt", "model", "org/other")


def test_every_pinned_repository_has_its_revision(custom):
    custom(TWO)
    assert models.revision_of("org/dettato") == A
    assert models.revision_of("Org/Mus-Large") == B  # ids are case-insensitive
    assert models.pin("org/dettato") == {"revision": A}
    for unlisted in ("org/other", "/a/local/folder", None):
        assert models.revision_of(unlisted) is None
        assert models.pin(unlisted) == {}


# ---------------------------------------------------------------------------
# The bundled registry
# ---------------------------------------------------------------------------


def test_the_bundled_registry_loads_and_pins_every_hub_repository():
    entries = models.registry().values()
    assert {e.server for e in entries} >= {"chat", "tts", "stt", "stt-batch", "amt"}
    for e in entries:
        if e.source == "hub":
            assert e.pinned, e.key  # parse() has checked each is a full commit id
        assert e.status in ("builtin", "vetted", "experimental", "deprecated")


def test_every_default_a_config_falls_back_to_is_listed():
    from named_pipes.amt.backends import BACKENDS as AMT_BACKENDS
    from named_pipes.stt.pipeline.engine import PipelineConfig
    from named_pipes.stt.server import STTConfig
    from named_pipes.stt_batch.backends import BACKENDS as BATCH_BACKENDS
    from named_pipes.stt_batch.diarize import DIARIZERS
    from named_pipes.tts.catalog import DEFAULT_MODEL

    assert models.default("tts", "model").alias == DEFAULT_MODEL
    pipeline = PipelineConfig()
    for kind in ("asr", "vad", "turn"):
        assert models.default("stt", kind).alias == getattr(pipeline, kind)
    assert models.default("stt", "aligner").alias == STTConfig().aligner
    for server, backends in (("amt", AMT_BACKENDS), ("stt-batch", BATCH_BACKENDS)):
        for backend in backends:
            assert models.default(server, "model", backend) is not None, backend
    assert {e.alias for e in models.entries("stt-batch", "diarizer")} == set(DIARIZERS)


def test_every_stt_component_names_a_module_that_exists():
    from named_pipes.stt.pipeline import registry as components

    for e in models.entries("stt"):
        assert e.slot in components.KINDS, e.key
        module = e.target.partition(":")[0]
        assert importlib.util.find_spec(module) is not None, e.key
    assert len(components.COMPONENTS) == len(models.entries("stt"))


def test_every_tts_model_has_a_profile_and_the_registry_names_it():
    from named_pipes.tts.catalog import CATALOG

    listed = {e.alias: e for e in models.entries("tts", "model")}
    assert [p.alias for p in CATALOG] == list(listed)
    for profile in CATALOG:
        assert profile.hub_id == listed[profile.alias].model
        assert profile.backend in listed[profile.alias].backends


# ---------------------------------------------------------------------------
# The servers' configs
# ---------------------------------------------------------------------------


def refused(make) -> str:
    with pytest.raises(pydantic.ValidationError) as info:
        make()
    return str(info.value)


def test_the_tts_server_loads_only_listed_models():
    from named_pipes.tts import TTSConfig

    TTSConfig(model="phonon")
    TTSConfig(model="mlx-community/Kokoro-82M-bf16")  # a listed model's repository
    assert "model registry" in refused(lambda: TTSConfig(model="someone/other-tts"))
    # A different quantisation is a different, unlisted repository.
    refused(lambda: TTSConfig(model="mlx-community/Kokoro-82M-4bit"))
    TTSConfig(model="someone/other-tts", allow_unvetted=True)


def test_an_stt_component_loads_only_its_listed_models():
    from named_pipes.stt import STTConfig

    STTConfig()
    assert "voxtral asr" in refused(lambda: STTConfig(asr_model="local/checkpoint"))
    STTConfig(asr_model="local/checkpoint", allow_unvetted=True)
    # Another entry of the same class lists this model: qwen3-8bit, for qwen3.
    STTConfig(aligner_model="mlx-community/Qwen3-ForcedAligner-0.6B-8bit")
    assert "qwen3 aligner" in refused(lambda: STTConfig(aligner_model="x/y"))


def test_the_stt_batch_server_loads_only_listed_models():
    from named_pipes.stt_batch import STTBatchConfig

    assert STTBatchConfig(backend="stub").model is None
    by_alias = STTBatchConfig(backend="parakeet", model="parakeet-v2")
    assert by_alias.model == "mlx-community/parakeet-tdt-0.6b-v2"  # what is loaded
    assert "backend parakeet" in refused(
        lambda: STTBatchConfig(backend="parakeet", model="x/y")
    )
    STTBatchConfig(backend="parakeet", model="x/y", allow_unvetted=True)
    assert "pyannote diarizer" in refused(
        lambda: STTBatchConfig(backend="stub", diarizer_kwargs={"model": "x/y"})
    )
    # The stub diarizer has no weights: its options are its own.
    STTBatchConfig(backend="stub", diarizer="stub", diarizer_kwargs={"model": "x/y"})


def test_the_chat_server_takes_any_model():
    from named_pipes.chat import ChatConfig

    assert ChatConfig(model="someone/any-llm").model == "someone/any-llm"


# ---------------------------------------------------------------------------
# A running server
# ---------------------------------------------------------------------------


@pytest.fixture
def pipes(tmp_path, monkeypatch):
    path = tmp_path / "pipes"
    path.mkdir()
    monkeypatch.setenv("NAMED_PIPES_DIR", str(path))
    return path


def test_a_server_lists_its_models_and_says_which_it_loaded(pipes):
    pytest.importorskip("soundfile")
    from named_pipes.stt_batch import STTBatchConfig, STTBatchServer

    config = STTBatchConfig(
        name=f"t{os.getpid()}reg{next(_names)}", backend="stub", verbose=False
    )
    with STTBatchServer(config) as server:
        server.listen()
        assert server.wait_until_ready(5)
        with ToolClient(config.name) as client:
            interfaces = client.request("list_interfaces")["interfaces"]
            listed = client.request("list_models")
            reported = client.request("get_config")["registry"]
    assert "models" in interfaces
    assert listed["event"] == "models"
    rows = {(m["slot"], m["alias"]): m for m in listed["models"]}
    assert rows[("model", "stub")]["status"] == "builtin"
    parakeet = rows[("model", "parakeet-v3")]
    assert parakeet["model"] == "mlx-community/parakeet-tdt-0.6b-v3"
    assert len(parakeet["revision"]) == 40
    assert ("aligner", "qwen3") in rows  # the aligners it shares with the STT server
    assert listed["current"] == {
        "model": "stub",
        "diarizer": "pyannote",
        "aligner": "qwen3",
    }
    assert reported["model"] == {"alias": "stub", "status": "builtin", "revision": None}


def test_a_client_cannot_lift_the_restriction_with_set_pipeline(pipes, monkeypatch):
    pytest.importorskip("numpy")
    import named_pipes.stt.server as stt_server

    monkeypatch.setattr(stt_server, "run_session", lambda *a, **k: None)
    config = stt_server.STTConfig(
        name=f"t{os.getpid()}reg{next(_names)}", preload=False, verbose=False
    )
    with stt_server.STTServer(config) as server:
        server.listen()
        with ToolClient(config.name) as client:
            answer = client.request(
                "set_pipeline", asr_model="local/checkpoint", allow_unvetted=True
            )
    assert answer["event"] == "error"
    assert "model registry" in answer["message"]


# ---------------------------------------------------------------------------
# A listed model is downloaded at its pinned revision
# ---------------------------------------------------------------------------


def test_the_chat_backend_asks_for_the_pinned_revision(monkeypatch):
    from named_pipes.chat.backends import Backend, create_backend

    calls = []

    def load(model, revision=None):
        calls.append((model, revision))
        return object(), object()

    monkeypatch.setitem(sys.modules, "mlx_lm", types.SimpleNamespace(load=load))
    listed = models.default("chat", "model", "mlx_lm")
    create_backend(Backend.MLX_LM, listed.model, {}, {}).load()
    create_backend(Backend.MLX_LM, "someone/any-llm", {}, {}).load()
    assert calls == [(listed.model, listed.revision), ("someone/any-llm", None)]


def test_a_loader_without_a_revision_is_handed_the_pinned_files(monkeypatch, tmp_path):
    fetched = []

    def hf_hub_download(repo, name, revision=None):
        fetched.append((repo, name, revision))
        return str(tmp_path / "snapshots" / revision / name)

    monkeypatch.setitem(
        sys.modules,
        "huggingface_hub",
        types.SimpleNamespace(hf_hub_download=hf_hub_download),
    )
    listed = models.get("stt-batch", "model", "parakeet-v3")
    folder = models.pinned_files(listed.model, ("config.json", "model.safetensors"))
    assert folder == str(tmp_path / "snapshots" / listed.revision)
    assert fetched == [
        (listed.model, "config.json", listed.revision),
        (listed.model, "model.safetensors", listed.revision),
    ]
    # An unlisted repository is left to the loader, as before.
    assert models.pinned_files("someone/other", ("config.json",)) is None
    assert len(fetched) == 2


# ---------------------------------------------------------------------------
# What is on this machine
# ---------------------------------------------------------------------------

ON_DISK = (
    f'[tts.model.x]\nmodel = "org/x"\nsource = "hub"\nrevision = "{A}"\n'
    '[stt.asr.variants]\nmodel = "y"\nsource = "hub"\n'
    f'[stt.asr.variants.repos]\n"org/y-small" = "{A}"\n"org/y-large" = "{B}"\n'
    '[stt.denoiser.d]\nmodel = "d.onnx"\nsource = "url"\n'
    '[[stt.denoiser.d.downloads]]\nurl = "https://example.org/d.onnx"\n'
    f'sha256 = "{C}"\npath = "den/d.onnx"\n'
    '[[stt.denoiser.d.downloads]]\nurl = "https://example.org/d.dll"\n'
    f'sha256 = "{C}"\npath = "den/d.dll"\nplatform = "Plan9-pdp11"\n'
    '[stt.isolator.packed]\nmodel = "iso"\nsource = "url"\n'
    '[[stt.isolator.packed.downloads]]\nurl = "https://example.org/iso.tar"\n'
    f'sha256 = "{C}"\npath = "iso/iso.tar"\nunpacked = "iso/iso"\n'
    '[stt.asr.own-cache]\nmodel = "medium"\nsource = "url"\n'
    '[stt.vad.packaged]\nsource = "package"\nrequires = ["pkg-a", "pkg-b"]\n'
    '[stt.vad.energy]\nsource = "none"\n'
)


@pytest.fixture
def caches(tmp_path, monkeypatch, custom):
    """Empty caches of our own, and the ``ON_DISK`` registry. The two folders."""
    for name in ("HF_HOME", "HUGGINGFACE_HUB_CACHE", "XDG_CACHE_HOME"):
        monkeypatch.delenv(name, raising=False)
    hub, downloads = tmp_path / "hub", tmp_path / "downloads"
    monkeypatch.setenv("HF_HUB_CACHE", str(hub))
    monkeypatch.setenv("NAMED_PIPES_MODELS", str(downloads))
    custom(ON_DISK)
    return hub, downloads


def cache_snapshot(hub, repo: str, sha: str, files: dict[str, bytes]) -> None:
    """Lay *files* out as the Hugging Face cache does: blobs, and links to them."""
    root = hub / ("models--" + repo.replace("/", "--"))
    (root / "blobs").mkdir(parents=True, exist_ok=True)
    (root / "snapshots" / sha).mkdir(parents=True)
    for name, content in files.items():
        blob = root / "blobs" / f"blob-{len(content)}-{name}"
        blob.write_bytes(content)
        (root / "snapshots" / sha / name).symlink_to(blob)


def state(key: str) -> on_disk.Installed:
    return on_disk.installed(models.registry()[key])


def test_the_hub_cache_is_found_as_hugging_face_finds_it(monkeypatch, tmp_path):
    for name in ("HF_HUB_CACHE", "HUGGINGFACE_HUB_CACHE", "HF_HOME", "XDG_CACHE_HOME"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("HOME", str(tmp_path))
    assert on_disk.hub_cache() == tmp_path / ".cache" / "huggingface" / "hub"
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "xdg"))
    assert on_disk.hub_cache() == tmp_path / "xdg" / "huggingface" / "hub"
    monkeypatch.setenv("HF_HOME", str(tmp_path / "hf"))
    assert on_disk.hub_cache() == tmp_path / "hf" / "hub"
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path / "elsewhere"))
    assert on_disk.hub_cache() == tmp_path / "elsewhere"


def test_a_hub_model_is_installed_when_its_pinned_revision_is_cached(caches):
    hub, _ = caches
    assert state("tts.model.x").state == "no"
    cache_snapshot(hub, "org/x", A, {"config.json": b"12", "model.bin": b"12345678"})
    found = state("tts.model.x")
    assert (found.state, found.where, found.size) == ("yes", "hub", 10)
    assert found.paths == (str(hub / "models--org--x" / "snapshots" / A),)


def test_another_revision_in_the_cache_is_not_the_pinned_one(caches):
    hub, _ = caches
    cache_snapshot(hub, "org/x", B, {"model.bin": b"12345678"})
    found = state("tts.model.x")
    assert found.state == "other revision"
    assert found.on_disk and found.size is None
    assert f"org/x at {B[:10]}" in found.detail


def test_an_entry_of_several_repositories_needs_any_one(caches):
    hub, _ = caches
    assert state("stt.asr.variants").state == "no"
    cache_snapshot(hub, "org/y-large", B, {"encoder.onnx": b"1234"})
    assert (state("stt.asr.variants").state, state("stt.asr.variants").size) == (
        "yes",
        4,
    )


def test_a_downloaded_file_is_looked_for_where_the_entry_says(caches):
    _, downloads = caches
    assert state("stt.denoiser.d").state == "no"
    (downloads / "den").mkdir(parents=True)
    (downloads / "den" / "d.onnx").write_bytes(b"123")
    found = state("stt.denoiser.d")
    assert (found.state, found.where, found.size) == ("yes", "downloads", 3)
    # (The file listed for another system is not needed on this one.)
    # A component whose library downloads for itself cannot be looked up.
    assert state("stt.asr.own-cache").state == "unknown"


def test_an_archive_is_installed_when_its_unpacked_folder_is_there(caches):
    _, downloads = caches
    (downloads / "iso").mkdir(parents=True)
    (downloads / "iso" / "iso.tar").write_bytes(b"1")  # not yet unpacked
    assert state("stt.isolator.packed").state == "no"
    (downloads / "iso" / "iso").mkdir()
    (downloads / "iso" / "iso" / "chunk.onnx").write_bytes(b"12345")
    found = state("stt.isolator.packed")
    assert (found.state, found.size) == ("yes", 5)


def test_a_packaged_model_is_installed_with_its_packages(caches, monkeypatch):
    versions = {"pkg-a": "1.0"}

    def version(name):
        if name not in versions:
            raise on_disk.metadata.PackageNotFoundError(name)
        return versions[name]

    monkeypatch.setattr(on_disk.metadata, "version", version)
    found = state("stt.vad.packaged")
    assert (found.state, found.detail) == ("no", "not installed: pkg-b")
    versions["pkg-b"] = "2.5"
    found = state("stt.vad.packaged")
    assert (found.state, found.where) == ("yes", "package")
    assert found.detail == "pkg-a 1.0, pkg-b 2.5" and found.size is None


def test_an_entry_without_weights_has_nothing_to_install(caches):
    assert state("stt.vad.energy").state == "none"
    assert not state("stt.vad.energy").on_disk


def test_a_file_two_snapshots_share_is_counted_once(caches):
    hub, _ = caches
    cache_snapshot(hub, "org/x", A, {"model.bin": b"12345678"})
    # A second repository's snapshot links to the same blob.
    other = hub / "models--org--y-small" / "snapshots" / A
    other.mkdir(parents=True)
    (other / "model.bin").symlink_to(
        hub / "models--org--x" / "blobs" / "blob-8-model.bin"
    )
    both = [state("tts.model.x"), state("stt.asr.variants")]
    assert [b.size for b in both] == [8, 8]
    assert on_disk.total_size(both) == 8


def test_sizes_read_as_a_person_writes_them():
    sizes = {None: "-", 0: "0 B", 523_000: "511 KB", 339 * 2**20: "339 MB"}
    for size, text in sizes.items():
        assert on_disk.human_size(size) == text
    assert on_disk.human_size(int(2.3 * 2**30)) == "2.3 GB"


# ---------------------------------------------------------------------------
# A file from a url is the file the registry pins
# ---------------------------------------------------------------------------


def served(tmp_path, content: bytes) -> tuple[str, str]:
    """A file to download: its ``file://`` address and its SHA-256."""
    import hashlib

    source = tmp_path / "served.bin"
    source.write_bytes(content)
    return source.as_uri(), hashlib.sha256(content).hexdigest()


def test_a_listed_download_is_looked_up_by_where_it_is_saved(caches):
    assert models.download("den/d.onnx").url == "https://example.org/d.onnx"
    assert models.download("den/nope.onnx") is None
    assert models.download("den/d.dll") is None  # for another system
    assert [d.path for d in models.downloads_in("den")] == ["den/d.onnx"]
    assert models.download("iso/iso.tar").kept == "iso/iso"


def test_a_download_is_checked_against_its_sha256(caches, tmp_path):
    from named_pipes.stt.enhance._download import fetch

    _, downloads = caches
    url, digest = served(tmp_path, b"the weights")
    item = models.Download(url=url, sha256=digest, path="den/w.bin")
    path = fetch(item)
    assert path == downloads / "den" / "w.bin"
    assert path.read_bytes() == b"the weights"
    # Next time it is there and right: nothing is fetched.
    (tmp_path / "served.bin").unlink()
    assert fetch(item) == path


def test_a_download_that_is_another_file_is_refused_and_not_kept(caches, tmp_path):
    from named_pipes.errors import ChecksumError
    from named_pipes.stt.enhance._download import fetch

    _, downloads = caches
    url, _ = served(tmp_path, b"something else")
    with pytest.raises(ChecksumError) as info:
        fetch(models.Download(url=url, sha256=C, path="den/w.bin"))
    assert C in str(info.value) and "has changed" in str(info.value)
    assert not (downloads / "den" / "w.bin").exists()


def test_a_copy_on_disk_that_is_another_file_is_fetched_again(caches, tmp_path):
    from named_pipes.stt.enhance._download import fetch

    _, downloads = caches
    (downloads / "den").mkdir(parents=True)
    (downloads / "den" / "w.bin").write_bytes(b"an older file")
    url, digest = served(tmp_path, b"the weights")
    path = fetch(models.Download(url=url, sha256=digest, path="den/w.bin"))
    assert path.read_bytes() == b"the weights"


def test_every_listed_download_of_the_bundled_registry_is_complete():
    listed = [(e, d) for e in models.registry().values() for d in e.downloads]
    assert {e.key for e, _ in listed} >= {"stt.denoiser.hush", "stt.isolator.voxlock"}
    for entry, d in listed:
        assert entry.source == "url", entry.key
        assert d.path.split("/")[0] == d.kept.split("/")[0], entry.key


# ---------------------------------------------------------------------------
# cpipe
# ---------------------------------------------------------------------------


def test_cpipe_lists_the_registry(capsys):
    cli.main(["--models", "stt-batch"])
    out = capsys.readouterr().out
    lines = out.splitlines()
    assert lines[0].split() == [
        "SERVER",
        "SLOT",
        "NAME",
        "STATUS",
        "INSTALLED",
        "REVISION",
        "MODEL",
        "LICENCE",
    ]
    assert any(
        line.startswith("stt-batch") and "parakeet-v3 *" in line for line in lines
    )
    assert not any(line.startswith("tts") for line in lines)
    cli.main(["--models"])
    assert any(line.startswith("tts") for line in capsys.readouterr().out.splitlines())


def test_cpipe_refuses_a_server_the_registry_does_not_have(capsys):
    with pytest.raises(SystemExit) as info:
        cli.main(["--models", "nope"])
    assert info.value.code == 1
    assert "no server 'nope'" in capsys.readouterr().err


def test_cpipe_allow_unvetted_reaches_the_config(pipes):
    pytest.importorskip("soundfile")
    strict = {
        "verbose": False,
        "align": False,
        "tts_model": None,
        "tts_voice": None,
        "isolate": False,
        "no_speakers": False,
        "stt_overrides": None,
        "chat_overrides": None,
        "amt_backend": None,
        "stt_batch_backend": "stub",
    }
    server = cli._make_server("stt-batch", **strict, allow_unvetted=True)
    try:
        assert server.config.allow_unvetted is True
    finally:
        server.close()
    server = cli._make_server("stt-batch", **strict)
    try:
        assert server.config.allow_unvetted is False
    finally:
        server.close()


def test_cpipe_models_says_what_is_installed(caches, capsys):
    hub, _ = caches
    cache_snapshot(hub, "org/x", A, {"model.bin": b"12345678"})
    cache_snapshot(hub, "org/y-small", B, {"encoder.onnx": b"1234"})  # not the pin
    cli.main(["--models"])
    rows = {
        f"{r[0]}.{r[1]}.{r[2]}": r[4:6]
        for r in (line.split() for line in capsys.readouterr().out.splitlines())
        if len(r) > 5 and r[0] in ("tts", "stt")
    }
    assert rows["tts.model.x"][0] == "yes"
    assert rows["stt.asr.variants"] == ["other", "rev"]
    assert rows["stt.denoiser.d"][0] == "no"
    assert rows["stt.asr.own-cache"][0] == "?"
    assert rows["stt.vad.energy"][0] == "-"


def test_cpipe_installed_lists_only_what_is_on_this_machine(caches, capsys):
    hub, downloads = caches
    cli.main(["--installed"])
    out = capsys.readouterr().out
    assert "No model the registry lists is on this machine." in out
    assert str(hub) in out and str(downloads) in out  # where it looked

    cache_snapshot(hub, "org/x", A, {"model.bin": b"x" * 2048})
    cache_snapshot(hub, "org/y-small", B, {"encoder.onnx": b"1234"})  # not the pin
    cli.main(["--installed"])
    out = capsys.readouterr().out
    lines = out.splitlines()
    assert lines[0].split() == [
        "SERVER",
        "SLOT",
        "NAME",
        "STATUS",
        "SIZE",
        "IN",
        "MODEL",
    ]
    listed = [line.split()[:3] for line in lines[1:] if line.startswith(("tts", "stt"))]
    assert listed == [["tts", "model", "x"], ["stt", "asr", "variants"]]
    assert "2 KB" in lines[1] and "other rev" in lines[2]
    assert "1 installed, 1 at another revision; 2 KB on disk" in out

    cli.main(["--installed", "tts"])
    out = capsys.readouterr().out
    assert "1 installed" in out and "variants" not in out
    with pytest.raises(SystemExit) as info:
        cli.main(["--installed", "nope"])
    assert info.value.code == 1


# ---------------------------------------------------------------------------
# The docs' model catalogue is generated from the registry
# ---------------------------------------------------------------------------


def test_the_catalogue_lists_every_model_once_under_its_modality():
    from named_pipes import catalog

    pages = catalog.pages()
    assert set(pages) == {"index.mdx"} | {f"{p.name}.mdx" for p in catalog.PAGES}
    seen = [
        (section.server, section.slot)
        for page in catalog.PAGES
        for section in page.sections
    ]
    assert len(seen) == len(set(seen))
    # Every slot of the registry has its table, so no model is left out.
    assert set(seen) == {(e.server, e.slot) for e in models.registry().values()}
    for entry in models.registry().values():
        shown = f"`{entry.alias}`"
        on_pages = [name for name, text in pages.items() if f"| {shown}" in text]
        if entry.alias in catalog.TEST_DOUBLES:
            continue
        assert on_pages, entry.key
    # Test doubles are not models to choose.
    assert "| `stub`" not in "".join(pages.values())


def test_catalogue_text_cannot_break_the_page():
    from named_pipes import catalog

    assert catalog._text("a <EOU> {b} | c") == "a &lt;EOU&gt; &#123;b&#125; \\| c"
    for text in catalog.pages().values():
        body = text.split("*/}", 1)[1]  # after the generated-file comment
        assert "{" not in body and "<" not in body


def test_the_catalogue_in_the_docs_is_up_to_date():
    """`python -m named_pipes.catalog docs/catalog` after changing models.toml."""
    from named_pipes import catalog

    folder = os.path.join(os.path.dirname(__file__), "..", "docs", "catalog")
    if not os.path.isdir(folder):
        pytest.skip("no docs folder (an installed package, not a checkout)")
    for name, text in catalog.pages().items():
        path = os.path.join(folder, name)
        assert os.path.isfile(path), f"{name} is missing: regenerate the catalogue"
        with open(path, encoding="utf-8") as f:
            assert f.read() == text, f"{name} is stale: regenerate the catalogue"
