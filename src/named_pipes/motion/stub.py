"""
© 2025–2026, Stefan Webb. Some Rights Reserved.

Except where otherwise noted, this work is licensed under a
Creative Commons Attribution-ShareAlike 4.0 International License
https://creativecommons.org/licenses/by-sa/4.0/deed.en

A ``motion`` server that loads no model, for tests and for client authors.

It answers on a 7-joint skeleton at 30 fps and interpolates between the
poses it is given: from the last context pose (or the T pose at the origin)
through the constrained poses, holding the last one. Its capabilities come
from :class:`MotionStubConfig`, so every refusal can be reached.

Usage:
    python -m named_pipes.motion.launch
    python -m named_pipes.motion.launch '{"text": false, "pose_frames": [10, 20]}'
"""

from collections.abc import Sequence

import numpy as np
from pydantic import BaseModel, model_validator

from named_pipes.motion.serving import (
    Motion,
    MotionInfo,
    MotionRefusal,
    MotionRequest,
    add_motion_handlers,
)
from named_pipes.tools.server import ToolServer

__all__ = [
    "DEFAULT_NUM_FRAMES",
    "MotionStubConfig",
    "MotionStubServer",
    "StubMotionBackend",
]

#: Frames generated when the request gives no ``num_frames``.
DEFAULT_NUM_FRAMES = 30

# (name, parent, offset from the parent in metres)
_JOINTS = [
    ("pelvis", -1, [0.0, 0.0, 0.0]),
    ("spine", 0, [0.0, 0.25, 0.0]),
    ("head", 1, [0.0, 0.45, 0.0]),
    ("left_hip", 0, [0.1, 0.0, 0.0]),
    ("left_foot", 3, [0.0, -0.85, 0.0]),
    ("right_hip", 0, [-0.1, 0.0, 0.0]),
    ("right_foot", 5, [0.0, -0.85, 0.0]),
]


class MotionStubConfig(BaseModel):
    """The stub's name and the capabilities it reports in ``motion_info``."""

    name: str = "motion"
    text: bool = True
    min_context_poses: int = 0
    max_context_poses: int = 16
    constraint_kinds: list[str] = ["pose"]
    free_timing: bool = True
    pose_frames: list[int] | None = None  # None: a pose may start at any frame

    @model_validator(mode="after")
    def _check(self) -> "MotionStubConfig":
        if self.min_context_poses < 0 or self.max_context_poses < 0:
            raise ValueError("context pose bounds must not be negative")
        if self.min_context_poses > self.max_context_poses:
            raise ValueError("min_context_poses is greater than max_context_poses")
        unknown = [kind for kind in self.constraint_kinds if kind != "pose"]
        if unknown:
            raise ValueError(f"unknown constraint kinds {unknown}; the stub has 'pose'")
        return self


def _slerp(q0: np.ndarray, q1: np.ndarray, alpha: float) -> np.ndarray:
    """Shortest-path slerp of quaternions ``[J,4]``, normalised to unit length."""
    dot = np.sum(q0 * q1, axis=-1, keepdims=True)
    q1 = np.where(dot < 0, -q1, q1)
    dot = np.clip(np.abs(dot), 0.0, 1.0)
    theta = np.arccos(dot)
    sin = np.sin(theta)
    near = sin < 1e-6  # nearly the same rotation: lerp is exact enough
    safe = np.where(near, 1.0, sin)
    w0 = np.where(near, 1.0 - alpha, np.sin((1.0 - alpha) * theta) / safe)
    w1 = np.where(near, alpha, np.sin(alpha * theta) / safe)
    out = w0 * q0 + w1 * q1
    return out / np.linalg.norm(out, axis=-1, keepdims=True)


class StubMotionBackend:
    """Interpolates between the given poses; see the module docstring."""

    def __init__(self, config: MotionStubConfig):
        self.config = config
        self._info = MotionInfo(
            model_name="stub",
            skeleton="stub",
            fps=30.0,
            joint_names=[name for name, _, _ in _JOINTS],
            joint_parents=[parent for _, parent, _ in _JOINTS],
            joint_offsets=np.array([o for _, _, o in _JOINTS], dtype=np.float32),
            tpose_rotations=np.tile(
                np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32), (len(_JOINTS), 1)
            ),
            foot_contact_joints=["left_foot", "right_foot"],
            text=config.text,
            min_context_poses=config.min_context_poses,
            max_context_poses=config.max_context_poses,
            constraint_kinds=list(config.constraint_kinds),
            free_timing=config.free_timing,
            min_frames=1,
            max_frames=300,
        )

    @property
    def load_error(self) -> str | None:
        return None

    def motion_info(self) -> MotionInfo:
        return self._info

    def pose_frames(self) -> Sequence[int] | None:
        return self.config.pose_frames

    def synthesize(self, request: MotionRequest) -> Motion:
        info = self._info
        if request.context_root_positions is not None:
            assert request.context_rotations is not None
            start = (request.context_root_positions[-1], request.context_rotations[-1])
        else:
            start = (np.zeros(3, dtype=np.float32), info.tpose_rotations)
        num_frames = (
            DEFAULT_NUM_FRAMES if request.num_frames is None else request.num_frames
        )

        keys: dict[int, tuple[np.ndarray, np.ndarray]] = {-1: start}
        timed_start: dict[int, int] = {}  # keyframe -> frame of its constraint
        for constraint in request.constraints:
            if constraint.frame is not None:
                for k in range(constraint.num_poses):
                    keys[constraint.frame + k] = (
                        constraint.root_positions[k],
                        constraint.rotations[k],
                    )
                    timed_start[constraint.frame + k] = constraint.frame
        for constraint in request.constraints:
            if constraint.frame is None:  # untimed: ends the motion on its first pose
                first = num_frames - 1
                for k in range(constraint.num_poses):
                    if first + k in timed_start:
                        raise MotionRefusal(
                            f"the untimed constraint's pose at frame {first + k} "
                            "overlaps the timed constraint at frame "
                            f"{timed_start[first + k]}"
                        )
                for k in range(constraint.num_poses):
                    keys[first + k] = (
                        constraint.root_positions[k],
                        constraint.rotations[k],
                    )

        frames = sorted(keys)
        roots = np.empty((num_frames, 3), dtype=np.float32)
        rotations = np.empty((num_frames, info.num_joints, 4), dtype=np.float32)
        for t in range(num_frames):
            if t in keys:
                roots[t], rotations[t] = keys[t]
                continue
            a = max(f for f in frames if f <= t)
            later = [f for f in frames if f > t]
            if not later:
                roots[t], rotations[t] = keys[a]
                continue
            b = later[0]
            alpha = (t - a) / (b - a)
            root_a, rot_a = (np.asarray(x, dtype=np.float64) for x in keys[a])
            root_b, rot_b = (np.asarray(x, dtype=np.float64) for x in keys[b])
            roots[t] = (1.0 - alpha) * root_a + alpha * root_b
            rotations[t] = _slerp(rot_a, rot_b, alpha)
        foot_contacts = np.ones(
            (num_frames, len(info.foot_contact_joints)), dtype=np.float32
        )
        return Motion(roots, rotations, foot_contacts)


class MotionStubServer(ToolServer):
    """A ``motion`` server backed by :class:`StubMotionBackend`."""

    def __init__(self, config: MotionStubConfig):
        super().__init__(
            config.name,
            description="Stub motion server: interpolates poses, loads no model.",
        )
        self.config = config
        add_motion_handlers(self, StubMotionBackend(config))

    def _list_interfaces(self) -> list[str]:
        return ["base", "motion"]

    def _get_config(self) -> dict:
        return self.config.model_dump()
