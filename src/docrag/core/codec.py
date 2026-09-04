"""base64/float16 codec for multivector transport between services."""

from __future__ import annotations

import base64

import numpy as np

from docrag.core.schemas import PackedArray


def pack(array: np.ndarray) -> PackedArray:
    """Encode a 2-D array as base64 float16.

    float16 is lossless enough here: ColPali L2-normalises every row inside
    `forward()`, so values sit in [-1, 1] where float16 has ~3 decimal digits of
    precision, and Qdrant stores the vectors as float16 anyway.
    """
    if array.ndim != 2:
        raise ValueError(f"expected a 2-D array, got shape {array.shape}")
    contiguous = np.ascontiguousarray(array, dtype=np.float16)
    return PackedArray(
        shape=list(contiguous.shape),
        dtype="float16",
        data=base64.b64encode(contiguous.tobytes()).decode("ascii"),
    )


def unpack(packed: PackedArray) -> np.ndarray:
    """Decode into a writable float32 array (Qdrant's client wants float32)."""
    raw = base64.b64decode(packed.data)
    flat = np.frombuffer(raw, dtype=np.dtype(packed.dtype))
    expected = int(np.prod(packed.shape))
    if flat.size != expected:
        raise ValueError(f"payload has {flat.size} values, shape {packed.shape} needs {expected}")
    return flat.reshape(packed.shape).astype(np.float32)


def to_multivector(packed: PackedArray) -> list[list[float]]:
    """Decode straight to the nested-list form the Qdrant client expects."""
    return unpack(packed).tolist()
