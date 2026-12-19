"""
© 2025–2026, Stefan Webb. Some Rights Reserved.

Except where otherwise noted, this work is licensed under a
Creative Commons Attribution-ShareAlike 4.0 International License
https://creativecommons.org/licenses/by-sa/4.0/deed.en

The Interface definitions are what ``get_interface`` hands to a client, and
they are written by hand. These tests read the servers' source and check that
what they send and accept is what the interfaces declare, so the two cannot
drift apart unnoticed.
"""

import ast
from collections import defaultdict
from pathlib import Path

import pytest

import named_pipes
from named_pipes.registry import INTERFACES
from named_pipes.tools.server import ToolServer

SRC = Path(named_pipes.__file__).parent

#: The subscription handshake belongs to the transport, not to an interface.
TRANSPORT_COMMANDS = {"subscribe", "unsubscribe"}
TRANSPORT_EVENTS = {"subscribed"}
#: Added by ToolServer to any reply; see ToolServer.send_event.
ENVELOPE_FIELDS = {"req_id"}

#: Position of the event name in each sending method's arguments.
SENDERS = {"send_event": 0, "broadcast": 0, "reply": 1, "send": 1}


def _declared_events() -> dict[str, tuple[set[str], bool]]:
    events: dict[str, tuple[set[str], bool]] = {}
    for interface in INTERFACES.values():
        for event in interface.events:
            fields, extra = events.get(event.name, (set(), False))
            fields = fields | {f.name for f in event.fields}
            events[event.name] = (fields, extra or event.extra_fields)
    return events


def _declared_commands() -> set[str]:
    return {c.name for interface in INTERFACES.values() for c in interface.commands}


def _server_sources() -> list[Path]:
    return [
        p for p in sorted(SRC.rglob("*.py")) if "app" not in p.relative_to(SRC).parts
    ]


def _sent_events() -> dict[str, list[tuple[set[str], str]]]:
    """event -> [(literal field names, where)] for every send with a literal name."""
    sent: dict[str, list[tuple[set[str], str]]] = defaultdict(list)
    for path in _server_sources():
        for node in ast.walk(ast.parse(path.read_text())):
            if not (
                isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
            ):
                continue
            index = SENDERS.get(node.func.attr)
            if index is None or len(node.args) <= index:
                continue
            name = node.args[index]
            if not (isinstance(name, ast.Constant) and isinstance(name.value, str)):
                continue
            fields = {kw.arg for kw in node.keywords if kw.arg is not None}
            sent[name.value].append((fields, f"{path.relative_to(SRC)}:{node.lineno}"))
    return sent


def _registered_commands() -> dict[str, str]:
    """command -> where, for every ``handler("name")`` with a literal name."""
    commands: dict[str, str] = {}
    for path in _server_sources():
        for node in ast.walk(ast.parse(path.read_text())):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr in ("handler", "_command")
                and node.args
                and isinstance(node.args[0], ast.Constant)
                and isinstance(node.args[0].value, str)
            ):
                commands[node.args[0].value] = f"{path.relative_to(SRC)}:{node.lineno}"
    return commands


def test_every_bundled_interface_is_registered():
    from named_pipes.interfaces import (
        AMT,
        ARDY,
        BASE,
        CHAT,
        JOBS,
        MOTION,
        PLAYBACK,
        STT,
        STT_BATCH,
        TTS,
    )

    for iface in (BASE, CHAT, TTS, STT, ARDY, MOTION, PLAYBACK, JOBS, AMT, STT_BATCH):
        assert INTERFACES[iface.name] is iface


def test_the_scan_finds_the_servers():
    """Guard against the checks below passing because they looked at nothing."""
    sent, commands = _sent_events(), _registered_commands()
    assert {"pong", "help", "speech", "tts_metrics"} <= set(sent)
    assert {"ping", "get_help", "subscribe"} <= set(commands)


def test_every_event_a_server_sends_is_declared():
    declared = _declared_events()
    undeclared = {
        event: [where for _, where in sends]
        for event, sends in _sent_events().items()
        if event not in declared and event not in TRANSPORT_EVENTS
    }
    assert undeclared == {}


def test_every_field_a_server_sends_is_declared():
    declared = _declared_events()
    wrong = []
    for event, sends in _sent_events().items():
        if event not in declared:
            continue
        fields, extra = declared[event]
        if extra:
            continue
        for sent_fields, where in sends:
            unknown = sent_fields - fields - ENVELOPE_FIELDS
            if unknown:
                wrong.append(f"{where}: '{event}' sends undeclared {sorted(unknown)}")
    assert wrong == []


def test_every_command_a_server_handles_is_declared():
    declared = _declared_commands()
    undeclared = {
        cmd: where
        for cmd, where in _registered_commands().items()
        if cmd not in declared and cmd not in TRANSPORT_COMMANDS
    }
    assert undeclared == {}


def test_every_reply_names_a_declared_event():
    declared = set(_declared_events())
    for interface in INTERFACES.values():
        for command in interface.commands:
            if command.reply:
                assert command.reply in declared, f"{interface.name}.{command.name}"


def test_base_commands_are_all_handled(tmp_path, monkeypatch):
    monkeypatch.setenv("NAMED_PIPES_DIR", str(tmp_path))
    with ToolServer("conform", description="d", help_text="h") as server:
        handled = set(server._handlers)
    declared = {c.name for c in INTERFACES["base"].commands}
    assert declared <= handled
    assert handled - declared == TRANSPORT_COMMANDS


@pytest.mark.parametrize("name", sorted(INTERFACES))
def test_interface_names_are_unique_within_it(name):
    interface = INTERFACES[name]
    commands = [c.name for c in interface.commands]
    events = [e.name for e in interface.events]
    assert len(commands) == len(set(commands))
    assert len(events) == len(set(events))
