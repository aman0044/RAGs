"""Contracts shared by every service.

Service-specific wire formats live with the service that owns them:
`colpali/schemas.py`, `vectorstore/schemas.py`, `retrieval/schemas.py`,
`ingestion/schemas.py`. Only what genuinely crosses all four boundaries is here.
"""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field


class PackedArray(BaseModel):
    """A 2-D float16 array as base64 bytes.

    The one type that crosses every service boundary: colpali emits it,
    retrieval and ingestion forward it verbatim, and the vectorstore is the only
    service that decodes it.

    A page embedding is 1031x128 floats. Serialised as JSON numbers that is
    ~2-3 MB per page; as base64 float16 it is ~264 KB. At ingest rates of
    hundreds of pages this is the difference between a working pipeline and one
    bottlenecked on JSON encoding -- and it is what makes an HTTP hop in front
    of Qdrant affordable at all.
    """

    shape: list[int]
    dtype: Literal["float16"] = "float16"
    data: str = Field(description="base64-encoded C-contiguous array bytes")


class ServiceHealth(BaseModel):
    """The shape every service's /readyz returns."""

    status: Literal["ready", "not ready"]
    service: str
    checks: dict[str, bool] = Field(default_factory=dict)


class DocumentSummary(BaseModel):
    """One document as listed, derived from its page-1 payload."""

    doc_id: str
    doc_name: str
    label: str | None = None
    page_count: int
    created_at: datetime | None = None


class DocumentList(BaseModel):
    """A page of documents. `next_offset` is opaque -- pass it back verbatim."""

    documents: list[DocumentSummary]
    next_offset: str | None = None
