"""The colpali service's wire format.

Imported by the CPU services through `colpali/client.py`, so this module must
stay free of torch -- only `colpali/model.py` and `colpali/pooling.py` may
import it.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

from docrag.core.schemas import PackedArray


class PageEmbedding(BaseModel):
    """Document-side: the full multivector plus its two pooled summaries."""

    full: PackedArray
    pooled_rows: PackedArray
    pooled_cols: PackedArray


class EmbedPagesResponse(BaseModel):
    """One embedding per submitted image, in the order they were submitted."""

    pages: list[PageEmbedding]


class EmbedTextRequest(BaseModel):
    """A batch of queries to embed. Capped at 32: the batch shares one GPU lock."""

    texts: list[str] = Field(min_length=1, max_length=32)


class EmbedTextResponse(BaseModel):
    """Queries have no pooled form: pooling is a document-side compression."""

    embeddings: list[PackedArray]


class ColpaliHealth(BaseModel):
    """Live model state. `resident_on_gpu` is the field that actually matters --
    an offloaded model still answers 200 while running ~100x slower."""

    status: Literal["ok", "degraded"]
    model: str
    device: str
    dtype: str
    resident_on_gpu: bool
    # Optional because they are meaningless on CPU. Together they answer "how
    # close is this process to its ceiling?" without shelling into the container.
    gpu_memory_limit_gib: float | None = None
    gpu_memory_reserved_gib: float | None = None
