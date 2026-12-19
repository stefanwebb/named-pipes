"""
© 2025–2026, Stefan Webb. Some Rights Reserved.

Except where otherwise noted, this work is licensed under a
Creative Commons Attribution-ShareAlike 4.0 International License
https://creativecommons.org/licenses/by-sa/4.0/deed.en

Tests for the stub server the C# client's tests run against
(``tests/ToolClient.Tests``), so a failure there is the client's.
"""

import os
import subprocess
import sys
import threading
from pathlib import Path

import pytest

from named_pipes import paths
from named_pipes.tools.client import ToolClient

STUB = Path(__file__).with_name("tool_stub_server.py")


@pytest.fixture(autouse=True)
def _private_pipe_dir(tmp_path, monkeypatch):
    """Pipes and locks go to this test's own folder, not /tmp."""
    monkeypatch.setenv(paths.PIPE_DIR_ENV, str(tmp_path))
    return tmp_path


def _start(name: str, *flags: str) -> subprocess.Popen:
    proc = subprocess.Popen(
        [sys.executable, str(STUB), name, *flags],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    )
    assert proc.stdout.readline().strip() == "ready"
    return proc


def _end(proc: subprocess.Popen) -> None:
    proc.stdin.close()  # the stub stops when its stdin closes
    assert proc.wait(10) == 0


def test_the_stub_answers_and_sends_lines_a_client_must_skip():
    name = f"t{os.getpid()}stub"
    proc = _start(name)
    try:
        with ToolClient(name) as client:
            assert client.request("greet", name="Ada")["message"] == "Hello, Ada!"
            assert client.request("garbage")["event"] == "garbage_sent"
            assert client.request("ping")["event"] == "pong"
    finally:
        _end(proc)
    assert not os.path.exists(paths.tool_pipe_path(name))


def test_the_deaf_stub_has_a_pipe_but_never_answers():
    name = f"t{os.getpid()}deaf"
    proc = _start(name, "--deaf")
    try:
        client = ToolClient(name)
        try:
            client.listen()
            assert client.subscribe(timeout=0.3) is False
        finally:
            client.close()
    finally:
        _end(proc)


def test_sigterm_stops_a_launched_server_and_removes_its_pipes(tmp_path):
    """`kill` is how most servers are stopped; it must not leave pipes behind."""
    name = "termed"
    env = {**os.environ, paths.PIPE_DIR_ENV: str(tmp_path)}
    config = '{"name": "termed", "model": "none", "verbose": false}'
    code = (
        "import sys, types; sys.modules['mlx_lm'] = types.SimpleNamespace("
        "load=lambda m: (None, None)); "
        "from named_pipes.chat import launch; sys.exit(launch.main())"
    )
    proc = subprocess.Popen(
        [
            sys.executable,
            "-c",
            code,
            config.replace('"none"', '"none", "backend": "mlx_lm"'),
        ],
        env=env,
        stdout=subprocess.PIPE,
        text=True,
    )
    try:
        assert "listening on" in proc.stdout.readline()
        assert (tmp_path / f"tool-{name}").exists()
        proc.terminate()
        assert proc.wait(10) == 0
    finally:
        if proc.poll() is None:
            proc.kill()
    assert sorted(os.listdir(tmp_path)) == []


@pytest.mark.parametrize("flag", [[], ["--deaf"]])
def test_the_stub_ends_when_its_stdin_closes(flag):
    name = f"t{os.getpid()}stdin"
    proc = _start(name, *flag)
    timer = threading.Timer(10, proc.kill)
    timer.start()
    try:
        _end(proc)
    finally:
        timer.cancel()
