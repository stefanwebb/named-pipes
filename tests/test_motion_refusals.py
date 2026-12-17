"""
© 2025–2026, Stefan Webb. Some Rights Reserved.

Except where otherwise noted, this work is licensed under a
Creative Commons Attribution-ShareAlike 4.0 International License
https://creativecommons.org/licenses/by-sa/4.0/deed.en

Every request a motion server refuses is answered with an ``error`` that
says why, generates nothing, and leaves the server answering the next one.
"""

import numpy as np
import pytest
from _motion_helpers import (
    context_fields,
    pose_constraint,
    serve_stub,
    unique_name,
)

from named_pipes.motion import MotionRequest, add_motion_handlers
from named_pipes.motion.stub import MotionStubConfig, StubMotionBackend
from named_pipes.tensors import encode_tensor
from named_pipes.tools.client import ToolClient
from named_pipes.tools.server import ToolServer


@pytest.fixture(autouse=True)
def _pipes_dir(tmp_path, monkeypatch):
    monkeypatch.setenv("NAMED_PIPES_DIR", str(tmp_path))


def _tensor(*shape: int) -> dict:
    return encode_tensor(np.zeros(shape, dtype=np.float32))


#: (id, stub config, refused synthesize fields, words in the message, valid fields)
CASES = [
    ("1-prompt", {"text": False}, {"prompt": "walk"}, ["prompt"], {}),
    (
        "2-half-a-context",
        {},
        {"context_root_positions": _tensor(2, 3)},
        ["context_root_positions", "context_rotations"],
        {},
    ),
    (
        "3-context-shape",
        {},
        {
            "context_root_positions": _tensor(2, 3),
            "context_rotations": _tensor(2, 6, 4),
        },
        ["context_rotations", "[2, 6, 4]", "[2, 7, 4]"],
        {},
    ),
    (
        "3-context-root-shape",
        {},
        {
            "context_root_positions": _tensor(2, 2),
            "context_rotations": _tensor(2, 7, 4),
        },
        ["context_root_positions", "[2, 2]", "[C, 3]"],
        {},
    ),
    (
        "4-context-count",
        {"min_context_poses": 2, "max_context_poses": 4},
        context_fields(1),
        ["context", "2", "4"],
        context_fields(2),
    ),
    ("5-constraints-not-a-list", {}, {"constraints": "pose"}, ["constraints"], {}),
    ("5-constraint-not-an-object", {}, {"constraints": [3]}, ["constraints"], {}),
    (
        "6-kind-not-accepted",
        {"constraint_kinds": []},
        {"constraints": [pose_constraint(1, frame=0)]},
        ["kind", "none"],
        {},
    ),
    (
        "6-unknown-kind",
        {},
        {"constraints": [{"kind": "seed"}]},
        ["kind", "pose"],
        {},
    ),
    (
        "7-missing-rotations",
        {},
        {"constraints": [{"kind": "pose", "root_positions": _tensor(1, 3)}]},
        ["constraints[0]", "rotations"],
        {},
    ),
    (
        "7-rotations-shape",
        {},
        {
            "constraints": [
                pose_constraint(1, frame=0),
                {
                    "kind": "pose",
                    "root_positions": _tensor(2, 3),
                    "rotations": _tensor(1, 7, 4),
                    "frame": 5,
                },
            ]
        },
        ["constraints[1]", "rotations", "[1, 7, 4]", "[2, 7, 4]"],
        {},
    ),
    (
        "7-no-poses",
        {},
        {
            "constraints": [
                {
                    "kind": "pose",
                    "root_positions": _tensor(0, 3),
                    "rotations": _tensor(0, 7, 4),
                }
            ]
        },
        ["constraints[0]", "root_positions", "[0, 3]"],
        {},
    ),
    (
        "8-frame-not-an-int",
        {},
        {"constraints": [pose_constraint(1, frame="3")]},
        ["frame"],
        {},
    ),
    (
        "8-frame-is-a-bool",
        {},
        {"constraints": [pose_constraint(1, frame=True)]},
        ["frame"],
        {},
    ),
    (
        "8-frame-negative",
        {},
        {"constraints": [pose_constraint(1, frame=-1)]},
        ["frame"],
        {},
    ),
    (
        "9-free-timing",
        {"free_timing": False},
        {"constraints": [pose_constraint(1)]},
        ["frame", "free_timing"],
        {},
    ),
    (
        "10-two-untimed",
        {},
        {"constraints": [pose_constraint(1), pose_constraint(1, seed=2)]},
        ["frame"],
        {},
    ),
    (
        "11-num-frames-with-untimed",
        {},
        {"constraints": [pose_constraint(1)], "num_frames": 10},
        ["num_frames"],
        {},
    ),
    ("12-num-frames-range", {}, {"num_frames": 301}, ["num_frames", "1", "300"], {}),
    ("12-num-frames-type", {}, {"num_frames": 2.5}, ["num_frames", "1", "300"], {}),
    (
        "13-pose-frames",
        {"pose_frames": [10, 20, 21, 22]},
        {"constraints": [pose_constraint(1, frame=11)], "num_frames": 30},
        ["11", "can place poses at frames 10, 20-22"],
        {"constraints": [pose_constraint(1, frame=20)], "num_frames": 30},
    ),
    (
        "14-overlap",
        {},
        {
            "constraints": [
                pose_constraint(2, frame=10),
                pose_constraint(1, frame=11, seed=2),
            ],
            "num_frames": 20,
        },
        ["frame", "constraints[0]", "constraints[1]"],
        {},
    ),
]


@pytest.mark.parametrize(
    ("config", "refused", "words", "valid"),
    [case[1:] for case in CASES],
    ids=[case[0] for case in CASES],
)
def test_a_refusal_is_reported_and_the_server_carries_on(config, refused, words, valid):
    with serve_stub(**config) as server, ToolClient(server.name) as client:
        reply = client.request("synthesize", timeout=5, **refused)
        assert reply is not None
        assert reply["event"] == "error", reply
        assert reply["cmd"] == "synthesize"
        for word in words:
            assert word in reply["message"], (word, reply["message"])

        again = client.request("synthesize", timeout=5, **valid)
        assert again is not None
        assert again["event"] == "synthesized", again


def test_a_null_field_counts_as_absent():
    with serve_stub(text=False) as server, ToolClient(server.name) as client:
        reply = client.request(
            "synthesize",
            timeout=5,
            prompt=None,
            context_root_positions=None,
            constraints=None,
            num_frames=None,
        )
        assert reply["event"] == "synthesized", reply
        assert reply["num_frames"] == 30


class _UnloadedBackend(StubMotionBackend):
    """A backend whose model failed to load, until the test says otherwise."""

    def __init__(self, error: str | None):
        super().__init__(MotionStubConfig())
        self.error = error
        self.calls = 0

    @property
    def load_error(self) -> str | None:
        return self.error

    def synthesize(self, request: MotionRequest):
        self.calls += 1
        return super().synthesize(request)


def test_a_model_that_failed_to_load_is_reported():
    backend = _UnloadedBackend("weights missing")
    with ToolServer(unique_name(), description="d", help_text="h") as server:
        add_motion_handlers(server, backend)
        server.listen()
        with ToolClient(server.name) as client:
            for cmd in ("motion_info", "synthesize"):
                reply = client.request(cmd, timeout=5)
                assert reply["event"] == "error"
                assert reply["cmd"] == cmd
                assert "model failed to load: weights missing" in reply["message"]
            assert backend.calls == 0

            backend.error = None
            assert client.request("synthesize", timeout=5)["event"] == "synthesized"
            assert backend.calls == 1


def test_a_backend_that_raises_is_reported_and_the_server_carries_on():
    class _Exploding(StubMotionBackend):
        def synthesize(self, request: MotionRequest):
            raise RuntimeError("bad weights")

    with ToolServer(unique_name(), description="d", help_text="h") as server:
        add_motion_handlers(server, _Exploding(MotionStubConfig()))
        server.listen()
        with ToolClient(server.name) as client:
            reply = client.request("synthesize", timeout=5)
            assert reply["event"] == "error"
            assert reply["cmd"] == "synthesize"
            assert "bad weights" in reply["message"]
            assert client.request("motion_info", timeout=5)["event"] == "motion_info"
