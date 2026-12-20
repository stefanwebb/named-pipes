"""
© 2025–2026, Stefan Webb. Some Rights Reserved.

Except where otherwise noted, this work is licensed under a
Creative Commons Attribution-ShareAlike 4.0 International License
https://creativecommons.org/licenses/by-sa/4.0/deed.en

Test groups. CI runs each group as its own job, in parallel
(.github/workflows/python-tests.yml); ``pytest --group stt-aec`` runs one
here. Every test file must belong to exactly one group, so a new file that
matches none fails collection instead of quietly never running in CI.
"""

from fnmatch import fnmatch
from pathlib import Path

import pytest

GROUPS: dict[str, tuple[str, ...]] = {
    # Pipes, the tool protocol, the shared ring, the interfaces and the
    # model registry (how it is read and enforced; no model is loaded).
    "transport": (
        "test_model_registry.py",
        "test_tool_*.py",
        "test_transport_*.py",
        "test_jobs_*.py",
        "test_data_named_pipe.py",
        "test_shared_ring.py",
        "test_interface_conformance.py",
    ),
    # What a person runs: cpipe, the dashboard and the voice cockpit example.
    "apps": (
        "test_cpipe_*.py",
        "test_install_hint.py",
        "test_tui.py",
        "test_voice_cockpit.py",
    ),
    "chat-ardy": (
        "test_chat_*.py",
        "test_ardy_*.py",
        "test_motion_*.py",
        "test_amt_*.py",
    ),
    "tts": ("test_tts_*.py",),
    # The STT server and the pipeline engine, with scripted components.
    "stt-server": (
        "test_stt_named_pipe.py",
        "test_stt_pipeline_engine.py",
        "test_stt_server_responsive.py",
        "test_stt_timings.py",
        "test_stt_word_timestamps.py",
        "test_stt_batch_*.py",
    ),
    # Recognisers, VADs, turn detectors and enhancers; mostly real models,
    # which skip where the package or the weights are missing.
    "stt-models": (
        "test_stt_asr_*.py",
        "test_stt_vad_*.py",
        "test_stt_turn_*.py",
        "test_stt_enhance_*.py",
        "test_stt_voxtral_*.py",
    ),
    "stt-aec": ("test_stt_aec_*.py",),
    "stt-align": (
        "test_stt_align_*.py",
        "test_stt_alignment.py",
        "test_stt_subprocess_aligner.py",
    ),
}


def group_of(filename: str) -> list[str]:
    """Every group whose patterns match ``filename``."""
    return [
        name
        for name, patterns in GROUPS.items()
        if any(fnmatch(filename, p) for p in patterns)
    ]


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption(
        "--group",
        choices=sorted(GROUPS),
        help="run only the tests in this group (see tests/conftest.py)",
    )


def pytest_collection_modifyitems(
    config: pytest.Config, items: list[pytest.Item]
) -> None:
    files = {Path(item.fspath).name for item in items}
    wrong = {f: group_of(f) for f in files if len(group_of(f)) != 1}
    if wrong:
        lines = [f"  {f}: {g or 'no group'}" for f, g in sorted(wrong.items())]
        raise pytest.UsageError(
            "every test file needs exactly one group in tests/conftest.py:\n"
            + "\n".join(lines)
        )
    group = config.getoption("--group")
    if group is None:
        return
    keep, deselected = [], []
    for item in items:
        in_group = group_of(Path(item.fspath).name) == [group]
        (keep if in_group else deselected).append(item)
    if deselected:
        config.hook.pytest_deselected(items=deselected)
    items[:] = keep
