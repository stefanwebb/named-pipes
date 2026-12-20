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

from named_pipes import models
from named_pipes.app import cli
from named_pipes.errors import RegistryError, UnlistedModelError
from named_pipes.tools.client import ToolClient

A = "a" * 40
B = "b" * 40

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
