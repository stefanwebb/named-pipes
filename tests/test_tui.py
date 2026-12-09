"""
© 2025–2026, Stefan Webb. Some Rights Reserved.

Except where otherwise noted, this work is licensed under a
Creative Commons Attribution-ShareAlike 4.0 International License
https://creativecommons.org/licenses/by-sa/4.0/deed.en

Tests for the dashboard, run headless against real servers.
"""

import asyncio
import os
import time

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


def test_the_dashboard_finds_a_server_and_learns_what_it_is():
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
                assert await _until(pilot, lambda: managed._state_val == "running")

    asyncio.run(scenario())


def test_a_managed_client_passes_on_events_but_not_its_own_housekeeping():
    """Its health checks and the interface definitions it fetches for itself
    are not traffic the user asked to see."""
    with ToolServer(_name("tuimc"), description="a server", help_text="h") as server:
        server.listen()
        managed = _ManagedClient(server.name)
        try:
            seen: list[dict] = []
            managed.on_event = seen.append
            deadline = time.monotonic() + 5
            while managed._discovering and time.monotonic() < deadline:
                time.sleep(0.01)
            assert not managed._discovering
            assert managed.interfaces == ["base"]

            assert any(managed.poll()[0] for _ in range(10)), "no pong at all"
            managed.send_command("get_help")
            while (
                "help" not in [m["event"] for m in seen] and time.monotonic() < deadline
            ):
                time.sleep(0.01)
            events = [m["event"] for m in seen]
            assert "help" in events
            assert "pong" not in events and "interface" not in events
        finally:
            managed.close()


def test_a_server_that_does_not_answer_does_not_stall_the_dashboard(monkeypatch):
    monkeypatch.setattr(_ManagedClient, "CONNECT_TIMEOUT_S", 0.2)
    name = _name("tuideaf")
    with ToolServer(name, description="deaf", help_text="h"):  # never listens
        with pytest.raises(ServerNotRespondingError):
            _ManagedClient(name)
        # The client that gave up took its pipe with it.
        assert not os.path.exists(f"/tmp/tool-{name}-{os.getpid()}")
