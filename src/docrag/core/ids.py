"""Deterministic identifiers.

The notebook used a global `point_id_counter` that restarted at 0 every run, so a
second ingest silently overwrote unrelated documents. Both IDs here are pure
functions of their inputs, which makes re-ingest idempotent instead of
destructive.
"""

from __future__ import annotations

import hashlib
import re
import uuid

# Stable namespace for this project's point IDs. Do not change: it would
# re-key every point in the collection.
POINT_NAMESPACE = uuid.uuid5(uuid.NAMESPACE_URL, "https://docrag.local/points")

_SAFE_SEGMENT = re.compile(r"\A[A-Za-z0-9._-]{1,128}\Z")


def compute_doc_id(pdf_bytes: bytes) -> str:
    """Content-address the document, so re-uploading the same file is a no-op."""
    return hashlib.sha256(pdf_bytes).hexdigest()[:32]


def point_id(user_id: str, doc_id: str, page: int) -> str:
    """Deterministic per-(tenant, document, page) UUID.

    user_id is part of the key, so two tenants uploading byte-identical files get
    the same doc_id but disjoint points.
    """
    return str(uuid.uuid5(POINT_NAMESPACE, f"{user_id}|{doc_id}|{page}"))


def safe_segment(value: str, *, what: str) -> str:
    """Validate a value that will become a filesystem path segment.

    user_id and doc_id reach the filesystem, so `../` and absolute paths have to
    be rejected at the boundary rather than sanitised silently.
    """
    if not _SAFE_SEGMENT.match(value):
        raise ValueError(f"invalid {what}: must be 1-128 chars of [A-Za-z0-9._-], got {value!r}")
    if value in {".", ".."}:
        raise ValueError(f"invalid {what}: {value!r}")
    return value
