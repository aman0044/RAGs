"""Fakes shared by the per-service route tests.

Not conftest.py: these are imported explicitly (`from fakes import ...`) so each
test module states which service boundaries it is standing in for.

Each fake stands in for one HTTP client, so a route test exercises the real
handler, the real auth dependency and the real response model while nothing
leaves the process.
"""

from __future__ import annotations

import io

import numpy as np
from PIL import Image

from docrag.colpali.schemas import EmbedTextResponse, PageEmbedding
from docrag.core.codec import pack
from docrag.vectorstore.schemas import ScoredPage

API_KEY = "test-key"
AUTH = {"X-API-Key": API_KEY, "X-User-Id": "alice"}


def png_bytes(size: tuple[int, int] = (64, 64)) -> bytes:
    """A real decodable PNG, for routes that reject undecodable uploads."""
    buffer = io.BytesIO()
    Image.new("RGB", size, "white").save(buffer, format="PNG")
    return buffer.getvalue()


class FakeStore:
    """Stands in for VectorStoreClient, keeping points in a dict by tenant.

    Async throughout, like the real client: the vectorstore split is what turned
    every one of these calls from a threaded sync call into an awaited one.
    """

    def __init__(self) -> None:
        """Start empty. Use `add` to seed points for a tenant."""
        self.points: dict[tuple[str, str, int], dict] = {}
        self.last_search: dict | None = None
        self.deleted: list[tuple[str, str]] = []

    def add(self, user_id: str, doc_id: str, page: int, **payload) -> None:
        """Seed one indexed page, shaped like a real Qdrant payload."""
        self.points[(user_id, doc_id, page)] = {
            "user_id": user_id,
            "doc_id": doc_id,
            "page": page,
            "doc_name": payload.get("doc_name", "doc.pdf"),
            "label": payload.get("label"),
            "page_count": payload.get("page_count", 1),
        }

    async def get_page_payload(self, ctx, doc_id, page):
        """Tenant-scoped lookup: another tenant's page reads as absent."""
        return self.points.get((ctx.user_id, doc_id, page))

    async def count(self, ctx, *, doc_id=None):
        """Count this tenant's points, optionally within one document."""
        return sum(
            1
            for (user, doc, _page) in self.points
            if user == ctx.user_id and (doc_id is None or doc == doc_id)
        )

    async def search(self, ctx, *, query_full, query_prefetch=None, top_k, label=None, doc_id=None):
        """Record the query, then return this tenant's points up to top_k."""
        # Shapes, not just counts: the whole point of the packed wire format is
        # that retrieval forwards what colpali produced without decoding it.
        self.last_search = {
            "user_id": ctx.user_id,
            "query_vectors": query_full.shape[0],
            "prefetch_vectors": None if query_prefetch is None else query_prefetch.shape[0],
            "top_k": top_k,
            "label": label,
            "doc_id": doc_id,
        }
        return [
            ScoredPage(score=17.5, payload=payload)
            for (user, _doc, _page), payload in self.points.items()
            if user == ctx.user_id
        ][:top_k]

    async def delete_document(self, ctx, doc_id):
        """Drop the tenant's pages for one document, recording the call."""
        self.deleted.append((ctx.user_id, doc_id))
        for key in [k for k in self.points if k[0] == ctx.user_id and k[1] == doc_id]:
            del self.points[key]

    async def list_documents(self, ctx, *, limit, offset=None):
        """Page-1 points only, mirroring how the real repo derives a document list."""
        return (
            [p for (u, _d, page), p in self.points.items() if u == ctx.user_id and page == 1][
                :limit
            ],
            None,
        )

    async def healthy(self):
        """Always ready."""
        return True

    async def aclose(self):
        """No pool to close."""
        return None


class FakeColpali:
    """Stands in for ColpaliClient, returning correctly-shaped zero vectors.

    Shapes are the point: 20 vectors for text, 1031/39 for images. They are what
    let a route test prove the right query form drove each retrieval stage.
    """

    def __init__(self) -> None:
        """Start with an empty call log."""
        self.calls: list[str] = []

    async def embed_queries(self, texts):
        """A ~20-vector text query, cheap enough to drive both retrieval stages."""
        self.calls.append("text")
        # ~20 vectors: a realistic text query length.
        return EmbedTextResponse(embeddings=[pack(np.zeros((20, 128), dtype=np.float32))])

    async def embed_query_image(self, data, filename="query.png"):
        """A 1031-vector image query plus the 39-vector pooled forms."""
        self.calls.append("image")
        return PageEmbedding(
            full=pack(np.zeros((1031, 128), dtype=np.float32)),
            pooled_rows=pack(np.zeros((39, 128), dtype=np.float32)),
            pooled_cols=pack(np.zeros((39, 128), dtype=np.float32)),
        )

    async def embed_pages(self, images):
        """One page embedding per image, in submission order."""
        self.calls.append(f"pages:{len(images)}")
        return [
            PageEmbedding(
                full=pack(np.zeros((1031, 128), dtype=np.float32)),
                pooled_rows=pack(np.zeros((39, 128), dtype=np.float32)),
                pooled_cols=pack(np.zeros((39, 128), dtype=np.float32)),
            )
            for _ in images
        ]

    async def healthy(self):
        """Always ready, and always reporting GPU residency."""
        return True

    async def aclose(self):
        """No pool to close."""
        return None
