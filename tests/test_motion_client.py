"""
© 2025–2026, Stefan Webb. Some Rights Reserved.

Except where otherwise noted, this work is licensed under a
Creative Commons Attribution-ShareAlike 4.0 International License
https://creativecommons.org/licenses/by-sa/4.0/deed.en

MotionClient against the stub server over real pipes.
"""

import numpy as np
import pytest
from _motion_helpers import poses, serve_stub

from named_pipes.motion import MotionClient, MotionError, PoseConstraint


@pytest.fixture(autouse=True)
def _pipes_dir(tmp_path, monkeypatch):
    monkeypatch.setenv("NAMED_PIPES_DIR", str(tmp_path))


def test_motion_info_decodes_the_skeleton():
    with serve_stub() as server, MotionClient(server.name) as client:
        info = client.motion_info()
    assert info.num_joints == 7
    assert info.joint_offsets.shape == (7, 3)
    assert info.tpose_rotations.shape == (7, 4)
    assert info.constraint_kinds == ["pose"]
    assert info.text is True


def test_synthesize_with_context_and_constraints():
    context = poses(0, 3)
    target_roots, target_rotations = poses(1, 1)
    with serve_stub() as server, MotionClient(server.name) as client:
        motion = client.synthesize(
            prompt="walk forward",
            context=context,
            constraints=[
                PoseConstraint(target_roots, target_rotations, frame=4),
                {
                    "kind": "pose",
                    "root_positions": poses(2, 1)[0],
                    "rotations": poses(2, 1)[1],
                    "frame": 8,
                },
            ],
            num_frames=10,
        )
    assert motion.num_frames == 10
    assert motion.rotations.shape == (10, 7, 4)
    assert motion.foot_contacts.shape == (10, 2)
    assert np.array_equal(motion.root_positions[4], target_roots[0])
    assert np.array_equal(motion.root_positions[8], poses(2, 1)[0][0])
    assert motion.elapsed_ms >= 0


def test_a_refusal_raises_motion_error():
    with serve_stub(text=False) as server, MotionClient(server.name) as client:
        with pytest.raises(MotionError) as caught:
            client.synthesize(prompt="walk")
        assert "prompt" in caught.value.message
        assert caught.value.message in str(caught.value)
        assert client.synthesize(num_frames=2).num_frames == 2
