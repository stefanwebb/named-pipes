"""
© 2025–2026, Stefan Webb. Some Rights Reserved.

Except where otherwise noted, this work is licensed under a
Creative Commons Attribution-ShareAlike 4.0 International License
https://creativecommons.org/licenses/by-sa/4.0/deed.en

Tests for the "which extra is missing" hint (named_pipes.utils.install_hint)
and for `cpipe --serve` printing it instead of a traceback.
"""

import tomllib
from pathlib import Path

import pytest

from named_pipes.app import cli
from named_pipes.utils import _EXTRA_MODULES, install_hint

PYPROJECT = Path(__file__).resolve().parents[1] / "pyproject.toml"


def _missing(name: str) -> ModuleNotFoundError:
    return ModuleNotFoundError(f"No module named {name!r}", name=name)


@pytest.mark.parametrize(
    ("kind", "module", "extra"),
    [
        ("tts", "numpy", "tts"),
        ("tts", "mlx_audio.tts", "tts"),  # a submodule names its package's extra
        ("tts", "pocket_tts", "pocket"),
        ("chat", "mlx_lm", "llm"),
        ("chat", "torch", "transformers"),
        ("stt", "onnxruntime", "stt"),
        ("stt", "silero_vad", "stt"),
        ("stt", "uroman", "align"),
        ("amt", "mido", "amt"),
        ("amt", "dettato", "amt"),
        ("amt", "torch", "amt"),
        ("amt", "muscriptor", "muscriptor"),
        ("stt-batch", "soundfile", "stt-batch"),
        ("stt-batch", "parakeet_mlx", "stt-batch"),
        ("stt-batch", "silero_vad", "stt-batch"),
    ],
)
def test_names_the_extra_that_installs_the_module(kind, module, extra):
    hint = install_hint(_missing(module), kind)
    assert f"The {kind} server needs the {module.split('.')[0]!r} module" in hint
    assert f'pip install "named-pipes[{extra}]"' in hint
    assert f'pip install -e ".[{extra}]"' in hint


def test_unknown_stt_module_points_at_the_component_list():
    hint = install_hint(_missing("sherpa_onnx"), "stt")
    assert "'sherpa_onnx'" in hint
    assert "cpipe --stt-components" in hint
    assert "pip install" not in hint


def test_unknown_module_is_still_named():
    hint = install_hint(_missing("somepkg"), "chat")
    assert hint == "The chat server needs the 'somepkg' module, which is not installed."


def test_other_errors_are_left_alone():
    assert install_hint(ValueError("bad config"), "tts") is None
    # A component's own message, raised without a module name.
    assert install_hint(ModuleNotFoundError("pip install silero-vad"), "stt") is None
    # A broken import inside this package is a bug, not a missing extra.
    assert install_hint(_missing("named_pipes.tts.nope"), "tts") is None


def test_every_hinted_extra_exists():
    extras = tomllib.loads(PYPROJECT.read_text())["project"]["optional-dependencies"]
    for kind, by_extra in _EXTRA_MODULES.items():
        assert set(by_extra) <= set(extras), kind


def test_serve_prints_the_hint_instead_of_a_traceback(monkeypatch, capsys):
    def serve(kind, **_):
        raise _missing("numpy")

    monkeypatch.setattr(cli, "_serve", serve)
    with pytest.raises(SystemExit) as exit_info:
        cli.main(["--serve", "tts"])
    message = str(exit_info.value.code)
    assert message.startswith("cpipe: The tts server needs the 'numpy' module")
    assert 'pip install "named-pipes[tts]"' in message


def test_serve_does_not_hide_a_bug_in_the_package(monkeypatch):
    def serve(kind, **_):
        raise _missing("named_pipes.tts.nope")

    monkeypatch.setattr(cli, "_serve", serve)
    with pytest.raises(ModuleNotFoundError):
        cli.main(["--serve", "tts"])
