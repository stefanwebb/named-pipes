"""
© 2025–2026, Stefan Webb. Some Rights Reserved.

Except where otherwise noted, this work is licensed under a
Creative Commons Attribution-ShareAlike 4.0 International License
https://creativecommons.org/licenses/by-sa/4.0/deed.en

Tests for the motion server's life around its model: it answers while the
weights load, says so to a client that is early, and stops when they cannot
be loaded. The model itself is a stand-in, as is torch where it is missing.
"""

import importlib
import importlib.util
import os
import sys
import threading
from unittest.mock import MagicMock

import pytest

from named_pipes.tools.client import ToolClient

INFO = {"model_name": "stub-model", "fps": 20.0}


@pytest.fixture
def ardy(monkeypatch):
    """The ardy server module, with model loading under the test's control."""
    if importlib.util.find_spec("torch") is None:
        monkeypatch.setitem(sys.modules, "torch", MagicMock())
        monkeypatch.delitem(sys.modules, "named_pipes.ardy.server", raising=False)
    module = importlib.import_module("named_pipes.ardy.server")

    gate = threading.Event()
    outcome: dict = {"error": None}

    def load_model(model, device):
        assert gate.wait(10)
        if outcome["error"] is not None:
            raise outcome["error"]
        return MagicMock(), {"model_name": "stub-model"}

    monkeypatch.setattr(module, "load_model", load_model)
    monkeypatch.setattr(module, "select_device", lambda requested=None: "cpu")
    monkeypatch.setattr(module.ArdyServer, "_build_info", lambda self: dict(INFO))
    yield module, gate, outcome
    gate.set()
    if isinstance(sys.modules.get("torch"), MagicMock):
        sys.modules.pop("named_pipes.ardy.server", None)


def _config(module):
    return module.ArdyConfig(name=f"t{os.getpid()}ardy")


def test_the_server_answers_while_the_model_loads(ardy):
    module, gate, _ = ardy
    with module.ArdyServer(_config(module)) as server:
        server.listen()
        with ToolClient(server.name) as client:
            assert client.request("ping", timeout=2)["event"] == "pong"
            assert client.request("get_state", timeout=2)["state"] == "loading"
            early = client.request("model_info", timeout=2)
            assert early["event"] == "error"
            assert "still loading" in early["message"]

            gate.set()
            assert server.wait_until_ready(5)
            info = client.request("model_info", timeout=2)
            assert info["event"] == "model_info"
            assert info["model_name"] == "stub-model"
            assert client.request("get_state", timeout=2)["state"] == "idle"


def test_a_model_that_cannot_be_loaded_stops_the_server(ardy):
    module, gate, outcome = ardy
    outcome["error"] = FileNotFoundError("config.yaml is missing")
    with module.ArdyServer(_config(module)) as server:
        stopped = server.listen()
        gate.set()
        assert stopped.wait(5), "the server kept running without a model"
        assert "config.yaml is missing" in server.load_error
        assert server._state is module.ArdyState.ERROR


def test_a_command_that_raises_is_answered_with_its_req_id(ardy):
    module, gate, _ = ardy
    gate.set()
    with module.ArdyServer(_config(module)) as server:
        server.listen()
        assert server.wait_until_ready(5)

        @server._command("explode", "exploded")
        def _explode(msg):
            raise RuntimeError("bad tensor")

        with ToolClient(server.name) as client:
            reply = client.request("explode", timeout=2)
            assert reply["event"] == "error"
            assert reply["cmd"] == "explode"
            assert "bad tensor" in reply["message"]
            assert client.request("get_state", timeout=2)["state"] == "idle"
