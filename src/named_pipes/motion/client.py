"""
© 2025–2026, Stefan Webb. Some Rights Reserved.

Except where otherwise noted, this work is licensed under a
Creative Commons Attribution-ShareAlike 4.0 International License
https://creativecommons.org/licenses/by-sa/4.0/deed.en

MotionClient — blocking client of the ``motion`` interface (see
``named_pipes.interfaces.motion``), for any motion server::

    with MotionClient() as client:
        info = client.motion_info()
        motion = client.synthesize(num_frames=30)
"""

from typing import Any

import numpy as np

from named_pipes.motion.serving import Motion, MotionInfo, PoseConstraint
from named_pipes.tensors import decode_tensor, encode_tensor
from named_pipes.tools.client import ToolClient

__all__ = ["DEFAULT_TIMEOUT", "MotionClient", "MotionError"]

DEFAULT_TIMEOUT = 60.0


class MotionError(RuntimeError):
    """The server answered with ``error``; ``message`` is its text."""

    def __init__(self, message: str):
        super().__init__(message)
        self.message = message


def _tensor(msg: dict, key: str) -> np.ndarray:
    array = decode_tensor(msg.get(key))
    if array is None:
        raise MotionError(f"reply carried no {key!r} field")
    return array


def _constraint_fields(constraint: PoseConstraint | dict) -> dict[str, Any]:
    if isinstance(constraint, PoseConstraint):
        return constraint.to_fields()
    return {
        key: encode_tensor(value) if isinstance(value, np.ndarray) else value
        for key, value in constraint.items()
    }


class MotionClient(ToolClient):
    """Blocking client for the ``motion`` interface.

    A call that gets no answer within the timeout raises ``TimeoutError``;
    one the server refuses raises :class:`MotionError`.
    """

    def __init__(self, name: str = "motion", timeout: float = DEFAULT_TIMEOUT):
        super().__init__(name)
        self.timeout = timeout

    def _call(self, cmd: str, timeout: float | None, **kwargs) -> dict:
        wait = self.timeout if timeout is None else timeout
        payload = {k: v for k, v in kwargs.items() if v is not None}
        reply = self.request(cmd, timeout=wait, **payload)
        if reply is None:
            raise TimeoutError(f"no answer to {cmd!r} within {wait:g} s")
        if reply.get("event") == "error":
            raise MotionError(str(reply.get("message", "server reported an error")))
        return reply

    def motion_info(self, timeout: float | None = None) -> MotionInfo:
        """The skeleton and what the model accepts."""
        return MotionInfo.from_event(self._call("motion_info", timeout))

    def synthesize(
        self,
        prompt: str | None = None,
        context: tuple[np.ndarray, np.ndarray] | None = None,
        constraints: list[PoseConstraint | dict] | None = None,
        num_frames: int | None = None,
        timeout: float | None = None,
    ) -> Motion:
        """Generate frames.

        ``context`` is ``(root_positions [C,3], rotations [C,J,4])``.
        ``constraints`` holds :class:`PoseConstraint` objects or raw dicts,
        whose NumPy arrays are encoded.
        """
        context_root = context_rot = None
        if context is not None:
            context_root = encode_tensor(context[0])
            context_rot = encode_tensor(context[1])
        reply = self._call(
            "synthesize",
            timeout,
            prompt=prompt,
            context_root_positions=context_root,
            context_rotations=context_rot,
            constraints=None
            if constraints is None
            else [_constraint_fields(c) for c in constraints],
            num_frames=num_frames,
        )
        return Motion(
            root_positions=_tensor(reply, "root_positions"),
            rotations=_tensor(reply, "rotations"),
            foot_contacts=_tensor(reply, "foot_contacts"),
            elapsed_ms=float(reply.get("elapsed_ms", 0.0)),
        )
