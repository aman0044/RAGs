"""The retrieval service's public contract."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class TextSearchRequest(BaseModel):
    """A text query, optionally narrowed to one label or one document."""

    query: str = Field(min_length=1, max_length=2000)
    top_k: int | None = None
    label: str | None = Field(default=None, description="Optional payload filter, e.g. 'policy'.")
    doc_id: str | None = Field(default=None, description="Restrict search to one document.")


class SearchHit(BaseModel):
    """One retrieved page, with everything needed to display it."""

    doc_id: str
    doc_name: str
    page: int
    label: str | None = None
    score: float = Field(
        description="Raw MaxSim score: a SUM over query vectors, so it is unbounded and "
        "NOT comparable between text queries (~20 vectors) and image queries (1031)."
    )
    image_url: str = Field(
        description="Path on this service. Page images are served by retrieval, not ingestion, "
        "so a hit and its image always come from the same host."
    )


class SearchResponse(BaseModel):
    """Hits in descending score order, plus the effective top_k after clamping."""

    query_kind: Literal["text", "image"]
    top_k: int
    took_ms: int
    hits: list[SearchHit]
