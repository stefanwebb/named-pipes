"""
© 2025–2026, Stefan Webb. Some Rights Reserved.

Except where otherwise noted, this work is licensed under a
Creative Commons Attribution-ShareAlike 4.0 International License
https://creativecommons.org/licenses/by-sa/4.0/deed.en

The stub motion server over real pipes: what it describes, the frames it
interpolates, and the req_id it echoes.
"""

import threading

import numpy as np
import pytest
from _motion_helpers import (
    context_fields,
    pose_constraint,
    poses,
    serve_stub,
)

from named_pipes.interfaces import MOTION
from named_pipes.tensors import decode_tensor
from named_pipes.tools.client import ToolClient

IDENTITY = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32)


@pytest.fixture(autouse=True)
def _pipes_dir(tmp_path, monkeypatch):
    monkeypatch.setenv("NAMED_PIPES_DIR", str(tmp_path))


def _synthesize(**fields) -> dict:
    with serve_stub() as server, ToolClient(server.name) as client:
        reply = client.request("synthesize", timeout=5, **fields)
    assert reply is not None
    assert reply["event"] == "synthesized", reply
    return reply


def _frames(reply: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    return (
        decode_tensor(reply["root_positions"]),
        decode_tensor(reply["rotations"]),
        decode_tensor(reply["foot_contacts"]),
    )


def test_info_and_interface():
    with serve_stub() as server, ToolClient(server.name) as client:
        info = client.request("motion_info", timeout=5)
        assert info["event"] == "motion_info"
        declared = {
            f.name for e in MOTION.events if e.name == "motion_info" for f in e.fields
        }
        assert declared <= set(info)
        assert info["model_name"] == "stub"
        assert info["fps"] == 30.0
        assert info["joint_names"] == [
            "pelvis",
            "spine",
            "head",
            "left_hip",
            "left_foot",
            "right_hip",
            "right_foot",
        ]
        assert info["joint_parents"] == [-1, 0, 1, 0, 3, 0, 5]
        assert decode_tensor(info["joint_offsets"]).shape == (7, 3)
        tpose = decode_tensor(info["tpose_rotations"])
        assert np.array_equal(tpose, np.tile(IDENTITY, (7, 1)))
        assert info["foot_contact_joints"] == ["left_foot", "right_foot"]
        assert (info["min_frames"], info["max_frames"]) == (1, 300)

        interface = client.request("get_interface", timeout=5, name="motion")
        assert interface["event"] == "interface"
        assert interface["interface"]["name"] == "motion"

        interfaces = client.request("list_interfaces", timeout=5)
        assert interfaces["interfaces"] == ["base", "motion"]


def test_context_then_a_timed_constraint():
    context_roots, context_rotations = poses(0, 4)
    target_roots, target_rotations = poses(1, 2)
    reply = _synthesize(
        **context_fields(4, seed=0),
        constraints=[pose_constraint(2, frame=10, seed=1)],
        num_frames=20,
    )
    roots, rotations, contacts = _frames(reply)
    assert reply["num_frames"] == 20
    assert roots.shape == (20, 3)
    assert rotations.shape == (20, 7, 4)
    assert contacts.shape == (20, 2)
    assert np.all(contacts == 1.0)
    for k in range(2):
        assert np.array_equal(roots[10 + k], target_roots[k])
        assert np.array_equal(rotations[10 + k], target_rotations[k])
    for t in range(12, 20):
        assert np.array_equal(roots[t], target_roots[1])
        assert np.array_equal(rotations[t], target_rotations[1])
    assert not np.array_equal(roots[0], context_roots[-1])
    assert not np.array_equal(rotations[0], context_rotations[-1])
    norms = np.linalg.norm(rotations, axis=-1)
    assert np.allclose(norms, 1.0, atol=1e-5)
    assert reply["elapsed_ms"] >= 0


def test_an_untimed_constraint_ends_the_default_length():
    target_roots, target_rotations = poses(1, 2)
    reply = _synthesize(constraints=[pose_constraint(2, seed=1)])
    roots, rotations, _ = _frames(reply)
    assert reply["num_frames"] == 30
    assert np.array_equal(roots[-1], target_roots[0])
    assert np.array_equal(rotations[-1], target_rotations[0])


def test_a_constraint_past_the_end_is_blended_toward():
    target_roots, target_rotations = poses(1, 1)
    reply = _synthesize(
        constraints=[pose_constraint(1, frame=50, seed=1)], num_frames=20
    )
    roots, rotations, _ = _frames(reply)
    assert roots.shape == (20, 3)
    assert not np.array_equal(roots[0], np.zeros(3, dtype=np.float32))
    for t in range(20):
        assert not np.array_equal(roots[t], target_roots[0])
        assert not np.array_equal(rotations[t], target_rotations[0])


def test_two_timed_constraints_are_each_hit():
    first_roots, first_rotations = poses(1, 1)
    second_roots, second_rotations = poses(2, 2)
    reply = _synthesize(
        constraints=[
            pose_constraint(2, frame=12, seed=2),
            pose_constraint(1, frame=4, seed=1),
        ],
        num_frames=16,
    )
    roots, rotations, _ = _frames(reply)
    assert np.array_equal(roots[4], first_roots[0])
    assert np.array_equal(rotations[4], first_rotations[0])
    for k in range(2):
        assert np.array_equal(roots[12 + k], second_roots[k])
        assert np.array_equal(rotations[12 + k], second_rotations[k])


@pytest.mark.parametrize(("num_frames", "expected"), [(5, 5), (None, 30)])
def test_nothing_given_holds_the_t_pose(num_frames, expected):
    fields = {} if num_frames is None else {"num_frames": num_frames}
    roots, rotations, _ = _frames(_synthesize(**fields))
    assert roots.shape == (expected, 3)
    assert np.array_equal(roots, np.zeros((expected, 3), dtype=np.float32))
    assert np.array_equal(rotations, np.tile(IDENTITY, (expected, 7, 1)))


def test_req_id_is_echoed():
    with serve_stub() as server, ToolClient(server.name) as client:
        replies: list[dict] = []
        arrived = threading.Event()

        @client.on_any
        def _collect(msg):
            if msg.get("req_id") == 7:
                replies.append(msg)
                arrived.set()

        for fields in (
            {"cmd": "motion_info"},
            {"cmd": "synthesize", "num_frames": 3},
            {"cmd": "synthesize", "num_frames": 0},
        ):
            arrived.clear()
            client.send_command(fields.pop("cmd"), req_id=7, **fields)
            assert arrived.wait(5)

    assert [r["event"] for r in replies] == ["motion_info", "synthesized", "error"]
    assert all(r["req_id"] == 7 for r in replies)
