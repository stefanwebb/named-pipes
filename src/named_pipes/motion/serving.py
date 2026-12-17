"""
© 2025–2026, Stefan Webb. Some Rights Reserved.

Except where otherwise noted, this work is licensed under a
Creative Commons Attribution-ShareAlike 4.0 International License
https://creativecommons.org/licenses/by-sa/4.0/deed.en

What every server of the ``motion`` interface shares (see
``named_pipes.interfaces.motion``): the typed values, the backend protocol,
the refusal checks in :func:`parse_synthesize`, and :func:`add_motion_handlers`,
which adds ``motion_info`` and ``synthesize`` to any ``ToolServer``.
"""

import time
from collections.abc import Sequence
from dataclasses import dataclass, field, fields
from typing import Any, ClassVar, Protocol

import numpy as np

from named_pipes.tensors import decode_tensor, encode_tensor
from named_pipes.tools.server import ToolServer

__all__ = [
    "Motion",
    "MotionBackend",
    "MotionInfo",
    "MotionRefusal",
    "MotionRequest",
    "PoseConstraint",
    "add_motion_handlers",
    "parse_synthesize",
]


class MotionRefusal(ValueError):
    """A request the model cannot honour. The string is sent to the client."""


def _require_tensor(msg: dict, key: str) -> np.ndarray:
    array = decode_tensor(msg.get(key))
    if array is None:
        raise ValueError(f"{key!r} is missing")
    return array


# --------------------------------------------------------------------------
# typed values
# --------------------------------------------------------------------------


@dataclass
class MotionInfo:
    """The skeleton and what the model accepts: the ``motion_info`` reply."""

    model_name: str
    skeleton: str
    fps: float
    joint_names: list[str]
    joint_parents: list[int]
    joint_offsets: np.ndarray  # [J, 3]
    tpose_rotations: np.ndarray  # [J, 4]
    foot_contact_joints: list[str]
    text: bool
    min_context_poses: int
    max_context_poses: int
    constraint_kinds: list[str]
    free_timing: bool
    min_frames: int
    max_frames: int

    _TENSORS: ClassVar[tuple[str, ...]] = ("joint_offsets", "tpose_rotations")

    @property
    def num_joints(self) -> int:
        return len(self.joint_names)

    def to_fields(self) -> dict[str, Any]:
        """The reply's fields, tensors encoded."""
        out = {f.name: getattr(self, f.name) for f in fields(self)}
        for key in self._TENSORS:
            out[key] = encode_tensor(np.asarray(out[key], dtype=np.float32))
        return out

    @classmethod
    def from_event(cls, msg: dict) -> "MotionInfo":
        """Decode a ``motion_info`` event."""
        values = {f.name: msg[f.name] for f in fields(cls)}
        for key in cls._TENSORS:
            values[key] = _require_tensor(msg, key)
        return cls(**values)


@dataclass
class PoseConstraint:
    """Poses ``[K,3]``/``[K,J,4]`` to reach; pose k at ``frame + k``.

    Without ``frame`` the model chooses when (only when ``free_timing``).
    """

    root_positions: np.ndarray
    rotations: np.ndarray
    frame: int | None = None

    kind: ClassVar[str] = "pose"

    @property
    def num_poses(self) -> int:
        return int(self.root_positions.shape[0])

    def to_fields(self) -> dict[str, Any]:
        """The constraint as sent on the wire."""
        out: dict[str, Any] = {
            "kind": self.kind,
            "root_positions": encode_tensor(self.root_positions),
            "rotations": encode_tensor(self.rotations),
        }
        if self.frame is not None:
            out["frame"] = self.frame
        return out


@dataclass
class MotionRequest:
    """A ``synthesize`` request that passed every check."""

    prompt: str | None = None
    context_root_positions: np.ndarray | None = None  # [C, 3]
    context_rotations: np.ndarray | None = None  # [C, J, 4]
    constraints: list[PoseConstraint] = field(default_factory=list)
    num_frames: int | None = None


@dataclass
class Motion:
    """Generated frames: ``[F,3]``, ``[F,J,4]`` and foot contacts ``[F,feet]``."""

    root_positions: np.ndarray
    rotations: np.ndarray
    foot_contacts: np.ndarray
    elapsed_ms: float = 0.0

    @property
    def num_frames(self) -> int:
        return int(self.root_positions.shape[0])


class MotionBackend(Protocol):
    """A motion model behind :func:`add_motion_handlers`."""

    def motion_info(self) -> MotionInfo: ...

    @property
    def load_error(self) -> str | None:
        """Why the model failed to load, or ``None``."""
        ...

    def pose_frames(self) -> Sequence[int] | None:
        """Frames a timed pose constraint may start at; ``None``: any frame ≥ 0."""
        ...

    def synthesize(self, request: MotionRequest) -> Motion:
        """Generate the frames. May raise :class:`MotionRefusal`."""
        ...


# --------------------------------------------------------------------------
# refusals
# --------------------------------------------------------------------------


def _shape(array: np.ndarray) -> list[int]:
    return [int(n) for n in array.shape]


def _check_shape(label: str, array: np.ndarray, expected: list[int | str]) -> None:
    """Refuse unless *array* has *expected* shape; a str entry matches any size."""
    shape = _shape(array)
    ok = len(shape) == len(expected) and all(
        isinstance(want, str) or got == want for got, want in zip(shape, expected)
    )
    if not ok:
        wanted = ", ".join(str(n) for n in expected)
        raise MotionRefusal(f"{label} has shape {shape}, expected [{wanted}]")


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _frame_runs(frames: Sequence[int]) -> str:
    """``[10, 20, 21, 22]`` -> ``"10, 20-22"``."""
    ordered = sorted(set(frames))
    runs: list[str] = []
    i = 0
    while i < len(ordered):
        j = i
        while j + 1 < len(ordered) and ordered[j + 1] == ordered[j] + 1:
            j += 1
        runs.append(str(ordered[i]) if i == j else f"{ordered[i]}-{ordered[j]}")
        i = j + 1
    return ", ".join(runs)


def _float32(array: np.ndarray) -> np.ndarray:
    return np.asarray(array, dtype=np.float32)


def parse_synthesize(
    msg: dict, info: MotionInfo, pose_frames: Sequence[int] | None = None
) -> MotionRequest:
    """Decode a ``synthesize`` command, or raise :class:`MotionRefusal`.

    The checks run in a fixed order and the first that applies is reported.
    A field sent as ``null`` counts as absent. Timed constraints come back in
    frame order, followed by the untimed one, if any.
    """
    joints = info.num_joints

    # 1. text
    prompt = msg.get("prompt")
    if prompt is not None and not info.text:
        raise MotionRefusal("this model takes no text prompt; leave out prompt")

    # 2-4. context
    raw_root = msg.get("context_root_positions")
    raw_rot = msg.get("context_rotations")
    if (raw_root is None) != (raw_rot is None):
        raise MotionRefusal(
            "send context_root_positions and context_rotations together, or neither"
        )
    context_root = context_rot = None
    count = 0
    if raw_root is not None:
        context_root = _require_tensor(msg, "context_root_positions")
        context_rot = _require_tensor(msg, "context_rotations")
        _check_shape("context_root_positions", context_root, ["C", 3])
        count = int(context_root.shape[0])
        _check_shape("context_rotations", context_rot, [count, joints, 4])
        context_root, context_rot = _float32(context_root), _float32(context_rot)
    if not info.min_context_poses <= count <= info.max_context_poses:
        raise MotionRefusal(
            f"got {count} context poses; this model takes "
            f"{info.min_context_poses} to {info.max_context_poses}"
        )

    # 5. constraints is a list of objects
    raw_constraints = msg.get("constraints")
    if raw_constraints is None:
        raw_constraints = []
    if not isinstance(raw_constraints, list) or not all(
        isinstance(entry, dict) for entry in raw_constraints
    ):
        raise MotionRefusal("constraints must be a list of objects")

    # 6. kinds
    accepted = ", ".join(info.constraint_kinds) or "none"
    for i, entry in enumerate(raw_constraints):
        kind = entry.get("kind")
        if kind is None or kind not in info.constraint_kinds:
            raise MotionRefusal(
                f"constraints[{i}] has kind {kind!r}; accepted kinds: {accepted}"
            )

    # 7. pose tensors
    constraints: list[PoseConstraint] = []
    for i, entry in enumerate(raw_constraints):
        for key in ("root_positions", "rotations"):
            if entry.get(key) is None:
                raise MotionRefusal(f"constraints[{i}].{key} is missing")
        root = _require_tensor(entry, "root_positions")
        rot = _require_tensor(entry, "rotations")
        _check_shape(f"constraints[{i}].root_positions", root, ["K", 3])
        poses = int(root.shape[0])
        _check_shape(f"constraints[{i}].rotations", rot, [poses, joints, 4])
        if poses == 0:
            raise MotionRefusal(
                f"constraints[{i}].root_positions has shape {_shape(root)}; "
                "a pose constraint needs at least one pose"
            )
        constraints.append(
            PoseConstraint(_float32(root), _float32(rot), entry.get("frame"))
        )

    # 8. frame is a non-negative int
    for i, constraint in enumerate(constraints):
        frame = constraint.frame
        if frame is not None and (not _is_int(frame) or frame < 0):
            raise MotionRefusal(
                f"constraints[{i}].frame must be an int ≥ 0, got {frame!r}"
            )

    # 9-11. untimed constraints
    untimed = [i for i, c in enumerate(constraints) if c.frame is None]
    if untimed and not info.free_timing:
        raise MotionRefusal(
            f"constraints[{untimed[0]}] has no frame; this model needs one "
            "(free_timing is false)"
        )
    if len(untimed) > 1:
        raise MotionRefusal(
            f"constraints {untimed} have no frame; at most one constraint may leave "
            "out frame"
        )
    num_frames = msg.get("num_frames")
    if num_frames is not None and untimed:
        raise MotionRefusal(
            f"constraints[{untimed[0]}] has no frame, so the model chooses the "
            "length; leave out num_frames"
        )

    # 12. num_frames
    if num_frames is not None and (
        not _is_int(num_frames) or not info.min_frames <= num_frames <= info.max_frames
    ):
        raise MotionRefusal(
            f"num_frames must be an int from {info.min_frames} to "
            f"{info.max_frames}, got {num_frames!r}"
        )

    # 13. frames the model can place poses at
    timed = [(i, c) for i, c in enumerate(constraints) if c.frame is not None]
    if pose_frames is not None:
        allowed = set(pose_frames)
        for i, constraint in timed:
            if constraint.frame not in allowed:
                raise MotionRefusal(
                    f"constraints[{i}] starts at frame {constraint.frame}; this model "
                    f"can place poses at frames {_frame_runs(pose_frames)}"
                )

    # 14. overlapping timed constraints
    for n, (i, first) in enumerate(timed):
        for j, second in timed[n + 1 :]:
            assert first.frame is not None and second.frame is not None
            if (
                first.frame < second.frame + second.num_poses
                and second.frame < first.frame + first.num_poses
            ):
                raise MotionRefusal(
                    f"constraints[{i}] (frame {first.frame}, {first.num_poses} poses) "
                    f"and constraints[{j}] (frame {second.frame}, "
                    f"{second.num_poses} poses) cover a common frame"
                )

    ordered = sorted((c for _, c in timed), key=lambda c: c.frame or 0)
    ordered += [constraints[i] for i in untimed]
    return MotionRequest(
        prompt=prompt,
        context_root_positions=context_root,
        context_rotations=context_rot,
        constraints=ordered,
        num_frames=num_frames,
    )


# --------------------------------------------------------------------------
# handlers
# --------------------------------------------------------------------------


def add_motion_handlers(server: ToolServer, backend: MotionBackend) -> None:
    """Add ``motion_info`` and ``synthesize`` to *server*, answered by *backend*.

    The handlers run on the server's listener thread, so the server answers
    nothing else while the backend synthesizes. A refusal is answered with
    ``error`` and generates nothing; after it, the server carries on.

    This does not add ``motion`` to the server's ``_list_interfaces()``: a
    server that serves the interface lists it itself.
    """

    def _not_loaded(cmd: str, pid: int | None) -> bool:
        error = backend.load_error
        if error is None:
            return False
        server.reply(pid, "error", cmd=cmd, message=f"model failed to load: {error}")
        return True

    @server.handler("motion_info")
    def _motion_info(msg: dict, pid: int | None) -> None:
        if _not_loaded("motion_info", pid):
            return
        server.reply(pid, "motion_info", **backend.motion_info().to_fields())

    @server.handler("synthesize")
    def _synthesize(msg: dict, pid: int | None) -> None:
        if _not_loaded("synthesize", pid):
            return
        try:
            request = parse_synthesize(
                msg, backend.motion_info(), backend.pose_frames()
            )
            start = time.perf_counter()
            motion = backend.synthesize(request)
            elapsed_ms = (time.perf_counter() - start) * 1000.0
        except MotionRefusal as exc:
            server.reply(pid, "error", cmd="synthesize", message=str(exc))
            return
        server.reply(
            pid,
            "synthesized",
            num_frames=motion.num_frames,
            root_positions=encode_tensor(motion.root_positions),
            rotations=encode_tensor(motion.rotations),
            foot_contacts=encode_tensor(motion.foot_contacts),
            elapsed_ms=elapsed_ms,
        )
