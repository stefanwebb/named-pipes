"""
© 2025–2026, Stefan Webb. Some Rights Reserved.

Except where otherwise noted, this work is licensed under a
Creative Commons Attribution-ShareAlike 4.0 International License
https://creativecommons.org/licenses/by-sa/4.0/deed.en

The tensor codec: NumPy arrays as JSON objects
``{"b64": ..., "shape": [...], "dtype": ...}``, for the interfaces that carry
tensors (``ardy``, ``motion``). Needs NumPy, so it is not imported by
``named_pipes/__init__.py``.
"""

import base64
from typing import Any

import numpy as np

__all__ = ["decode_tensor", "encode_tensor"]

# dtypes accepted on the wire; anything else must be cast by the caller
_ALLOWED_DTYPES = {"float32", "float64", "int64", "int32", "uint8", "bool"}


def encode_tensor(array) -> dict[str, Any]:
    """Encode an ndarray as ``{"b64": ..., "shape": [...], "dtype": ...}``.

    float64 is narrowed to float32 on the wire: motion data does not need the
    precision and it halves every payload.
    """
    array = np.ascontiguousarray(array)
    if array.dtype == np.float64:
        array = array.astype(np.float32)
    name = np.dtype(array.dtype).name
    if name not in _ALLOWED_DTYPES:
        raise ValueError(f"dtype {name!r} is not supported on the wire; cast it first")
    return {
        "b64": base64.b64encode(array.tobytes()).decode("ascii"),
        "shape": list(array.shape),
        "dtype": name,
    }


def decode_tensor(obj) -> np.ndarray | None:
    """Inverse of :func:`encode_tensor`. Passes ``None`` through unchanged."""
    if obj is None:
        return None
    if isinstance(obj, np.ndarray):
        return obj
    name = obj.get("dtype", "float32")
    if name not in _ALLOWED_DTYPES:
        raise ValueError(f"dtype {name!r} is not supported on the wire")
    raw = base64.b64decode(obj["b64"])
    return np.frombuffer(raw, dtype=np.dtype(name)).reshape(tuple(obj["shape"]))
