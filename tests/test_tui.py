"""
© 2025–2026, Stefan Webb. Some Rights Reserved.

Except where otherwise noted, this work is licensed under a
Creative Commons Attribution-ShareAlike 4.0 International License
https://creativecommons.org/licenses/by-sa/4.0/deed.en

Tests for the dashboard, run headless against real servers.
"""

import asyncio
import os

import pytest

from named_pipes.app.tui import TuiApp, _ManagedClient
from named_pipes.errors import ServerNotRespondingError
from named_pipes.tools.server import ToolServer


def _name(tag: str) -> str:
    return f"t{os.getpid()}{tag}"


async def _until(pilot, predicate, timeout: float = 5.0) -> bool:
    for _ in range(int(timeout / 0.05)):
        if predicate():
            return True
        await pilot.pause(0.05)
    return False


def test_the_dashboard_finds_a_server_and_follows_its_events():
    async def scenario():
        with ToolServer(_name("tui"), description="a server", help_text="h") as server:
            server.listen()
            app = TuiApp()
            async with app.run_test() as pilot:
                clients = app._managed_clients
                assert await _until(
                    pilot,
                    lambda: server.name in clients and clients[server.name].interfaces,
                )
                managed = clients[server.name]
                assert managed.description == "a server"
                assert managed.interfaces == ["base"]

                seen: list[dict] = []
                managed.on_event = seen.append
                managed.send_command("get_help")
                assert await _until(pilot, lambda: bool(seen))
                # poll() allows the server half a second; a busy machine may
                # need more than one go.
                assert any(managed.poll() == (True, "running") for _ in range(10))
                # Its own health checks are not shown as traffic.
                assert [m["event"] for m in seen] == ["help"]

    asyncio.run(scenario())


def test_a_server_that_does_not_answer_does_not_stall_the_dashboard(monkeypatch):
    monkeypatch.setattr(_ManagedClient, "CONNECT_TIMEOUT_S", 0.2)
    name = _name("tuideaf")
    with ToolServer(name, description="deaf", help_text="h"):  # never listens
        with pytest.raises(ServerNotRespondingError):
            _ManagedClient(name)
        # The client that gave up took its pipe with it.
        assert not os.path.exists(f"/tmp/tool-{name}-{os.getpid()}")
