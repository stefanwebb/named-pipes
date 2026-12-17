"""
© 2025–2026, Stefan Webb. Some Rights Reserved.

Except where otherwise noted, this work is licensed under a
Creative Commons Attribution-ShareAlike 4.0 International License
https://creativecommons.org/licenses/by-sa/4.0/deed.en

What the motion tests share: a running stub server built from config
overrides, and poses to send it.
"""

import itertools
import os
from collections.abc import Iterator
from contextlib import contextmanager

import numpy as np

from named_pipes.motion.stub import MotionStubConfig, MotionStubServer
from named_pipes.tensors import encode_tensor

NUM_JOINTS = 7
_names = itertools.count(1)


def unique_name() -> str:
    return f"t{os.getpid()}motion{next(_names)}"


@contextmanager
def serve_stub(**overrides) -> Iterator[MotionStubServer]:
    """A listening stub server; set ``NAMED_PIPES_DIR`` first."""
    config = MotionStubConfig(name=unique_name(), **overrides)
    with MotionStubServer(config) as server:
        server.listen()
        yield server


def unit_quaternions(rng: np.random.Generator, *shape: int) -> np.ndarray:
    q = rng.standard_normal((*shape, 4))
    return (q / np.linalg.norm(q, axis=-1, keepdims=True)).astype(np.float32)


def poses(seed: int, count: int) -> tuple[np.ndarray, np.ndarray]:
    """*count* distinct poses: root positions ``[count,3]``, rotations ``[count,7,4]``."""
    rng = np.random.default_rng(seed)
    roots = rng.standard_normal((count, 3)).astype(np.float32)
    return roots, unit_quaternions(rng, count, NUM_JOINTS)


def context_fields(count: int, seed: int = 0) -> dict:
    roots, rotations = poses(seed, count)
    return {
        "context_root_positions": encode_tensor(roots),
        "context_rotations": encode_tensor(rotations),
    }


def pose_constraint(count: int, frame: int | None = None, seed: int = 1) -> dict:
    """A ``pose`` constraint as sent on the wire."""
    roots, rotations = poses(seed, count)
    out = {
        "kind": "pose",
        "root_positions": encode_tensor(roots),
        "rotations": encode_tensor(rotations),
    }
    if frame is not None:
        out["frame"] = frame
    return out
