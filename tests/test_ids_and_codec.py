"""Identifier determinism and the multivector wire codec."""

from __future__ import annotations

import numpy as np
import pytest

from docrag.core.codec import pack, to_multivector, unpack
from docrag.core.ids import compute_doc_id, point_id, safe_segment


def test_doc_id_is_content_addressed():
    assert compute_doc_id(b"same bytes") == compute_doc_id(b"same bytes")
    assert compute_doc_id(b"a") != compute_doc_id(b"b")
    assert len(compute_doc_id(b"x")) == 32


def test_point_id_is_stable_and_tenant_scoped():
    # Idempotent re-ingest depends on this: the notebook's global counter
    # produced a different id every run, so a second ingest overwrote unrelated
    # documents.
    assert point_id("alice", "doc1", 1) == point_id("alice", "doc1", 1)
    assert point_id("alice", "doc1", 1) != point_id("alice", "doc1", 2)
    # Two tenants uploading byte-identical files must not collide.
    assert point_id("alice", "doc1", 1) != point_id("bob", "doc1", 1)


@pytest.mark.parametrize(
    "value", ["../etc/passwd", "a/b", "", "x" * 129, ".", "..", "with space", "sub\\dir"]
)
def test_safe_segment_rejects_path_traversal(value):
    with pytest.raises(ValueError):
        safe_segment(value, what="user_id")


@pytest.mark.parametrize("value", ["alice", "user_1", "a.b-c", "0" * 32])
def test_safe_segment_accepts_ordinary_ids(value):
    assert safe_segment(value, what="user_id") == value


def test_codec_roundtrip_preserves_unit_vectors():
    rng = np.random.default_rng(0)
    array = rng.normal(size=(1031, 128)).astype(np.float32)
    array /= np.linalg.norm(array, axis=1, keepdims=True)

    restored = unpack(pack(array))

    assert restored.shape == (1031, 128)
    assert restored.dtype == np.float32
    # float16 over [-1, 1] holds ~3 decimal digits, which is far below the
    # precision Qdrant keeps anyway (it stores these as float16).
    assert np.abs(restored - array).max() < 1e-3


def test_to_multivector_returns_nested_lists():
    result = to_multivector(pack(np.zeros((2, 3), dtype=np.float32)))
    assert result == [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]


def test_unpack_rejects_shape_mismatch():
    packed = pack(np.zeros((2, 3), dtype=np.float32))
    packed.shape = [5, 5]
    with pytest.raises(ValueError, match="needs 25"):
        unpack(packed)
