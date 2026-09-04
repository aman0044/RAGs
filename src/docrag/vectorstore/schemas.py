"""The vectorstore service's wire format.

Note what is *absent*: no request model carries a `user_id`. The tenant travels
in the `X-Tenant-Id` header and is read in exactly one place
(`vectorstore/deps.py`), so no handler can be written that takes a tenant from
a body field. tests/test_tenant_isolation.py fails the build if one appears.

Vectors cross this boundary as `PackedArray` (base64 float16), not as JSON
numbers: a page is 1031x128, which is ~264 KB packed against ~2-3 MB as JSON.
Callers forward exactly what colpali produced, so the only decode in the whole
pipeline happens here, immediately before the Qdrant client call.
"""

from __future__ import annotations

from pydantic import BaseModel, Field

from docrag.core.schemas import PackedArray


class PackedPageVectors(BaseModel):
    """One page's three representations, as they came off colpali."""

    page: int = Field(ge=1)
    full: PackedArray
    pooled_rows: PackedArray
    pooled_cols: PackedArray
    image_path: str


class UpsertPagesRequest(BaseModel):
    """One batch of a document's pages. Batches of one document, not many."""

    doc_id: str
    doc_name: str
    label: str | None = None
    page_count: int = Field(ge=0)
    pages: list[PackedPageVectors] = Field(min_length=1)


class UpsertPagesResponse(BaseModel):
    """How many points were written. Equals `len(pages)` unless something changed."""

    upserted: int


class SearchPagesRequest(BaseModel):
    """A two-stage retrieval request, with the query still packed."""

    query_full: PackedArray
    query_prefetch: PackedArray | None = Field(
        default=None,
        description="Cheap pooled form for the first stage. Text queries omit it "
        "(~20 vectors is cheap enough to drive both stages); image queries must "
        "supply it, because a 1031-vector query is 1031^2 dot products per candidate.",
    )
    top_k: int = Field(ge=1)
    label: str | None = None
    doc_id: str | None = None


class ScoredPage(BaseModel):
    """One hit: a raw MaxSim score and the whole stored payload, unshaped."""

    score: float
    payload: dict


class SearchPagesResponse(BaseModel):
    """Hits in descending score order."""

    points: list[ScoredPage]


class PayloadPage(BaseModel):
    """A page of raw Qdrant payloads. The caller shapes them into its own model."""

    payloads: list[dict]
    next_offset: str | None = None


class PagePayloadResponse(BaseModel):
    """One page's payload. Absence is a 404, not an empty body."""

    payload: dict


class CountResponse(BaseModel):
    """An exact point count -- callers branch on zero, so an estimate would mislead."""

    count: int
