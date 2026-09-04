"""The only module permitted to talk to Qdrant -- and it lives in the only
service permitted to import it.

Multi-tenancy is enforced structurally rather than by convention: every read and
write goes through `_tenant_filter`, which unconditionally prepends the
`user_id` term. Two things guard that:

* process isolation -- retrieval and ingestion reach Qdrant only through
  `vectorstore/client.py`, so they have no client with which to build an
  unfiltered query, and Qdrant is not published to them;
* tests/test_tenant_isolation.py, which fails the build if a Qdrant client is
  constructed or called anywhere outside this file.

The client here is synchronous on purpose: `vectorstore/main.py` wraps each call
in `asyncio.to_thread`, which is why no other service needs threads for Qdrant.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import UTC, datetime

from qdrant_client import QdrantClient, models

from docrag.core.config import (
    COLPALI_DIM,
    VEC_FULL,
    VEC_POOLED_COLS,
    VEC_POOLED_ROWS,
    Settings,
)
from docrag.core.ids import point_id
from docrag.core.tenancy import TenantContext

log = logging.getLogger(__name__)

MultiVector = list[list[float]]


@dataclass(slots=True)
class PageVectors:
    """One page's three representations, ready to upsert."""

    page: int
    full: MultiVector
    pooled_rows: MultiVector
    pooled_cols: MultiVector
    image_path: str


class QdrantRepo:
    """Every Qdrant operation this project performs, each tenant-filtered.

    Synchronous, because the Qdrant client is: `vectorstore/main.py` wraps each
    call in `asyncio.to_thread`.
    """

    def __init__(self, client: QdrantClient, settings: Settings) -> None:
        """Wrap an existing client. Injected so tests can drive a fake or `:memory:`."""
        self._client = client
        self._settings = settings
        self._collection = settings.collection_name

    @classmethod
    def from_settings(cls, settings: Settings) -> QdrantRepo:
        """Build the real client. The one call site is the vectorstore's lifespan."""
        client = QdrantClient(
            url=settings.qdrant_url,
            api_key=settings.qdrant_api_key,
            prefer_grpc=settings.qdrant_prefer_grpc,
            grpc_port=settings.qdrant_grpc_port,
            timeout=settings.search_timeout_s,
        )
        return cls(client, settings)

    def close(self) -> None:
        """Close the underlying connection. Called from the service's shutdown."""
        self._client.close()

    # -- bootstrap -----------------------------------------------------------
    def ensure_collection(self) -> None:
        """Create the collection and payload indexes if absent. Idempotent."""
        if not self._client.collection_exists(self._collection):
            log.info("creating collection %s", self._collection)
            self._client.create_collection(
                collection_name=self._collection,
                vectors_config={
                    # 1031x128. Rerank-only: m=0 builds no HNSW graph, which would
                    # be enormous and useless for a vector set this wide.
                    VEC_FULL: models.VectorParams(
                        size=COLPALI_DIM,
                        distance=models.Distance.COSINE,
                        multivector_config=models.MultiVectorConfig(
                            comparator=models.MultiVectorComparator.MAX_SIM
                        ),
                        hnsw_config=models.HnswConfigDiff(m=0),
                        datatype=models.Datatype.FLOAT16,
                        on_disk=True,
                    ),
                    # 39x128 each, HNSW-indexed and RAM-resident: the first stage.
                    VEC_POOLED_ROWS: _pooled_params(),
                    VEC_POOLED_COLS: _pooled_params(),
                },
            )

        # is_tenant makes Qdrant physically group each tenant's points into their
        # own segments, so a filtered search reads only that tenant's data. This
        # is the whole reason one collection is safe for many users.
        self._ensure_index(
            "user_id",
            models.KeywordIndexParams(type=models.KeywordIndexType.KEYWORD, is_tenant=True),
        )
        self._ensure_index("doc_id", models.PayloadSchemaType.KEYWORD)
        self._ensure_index("label", models.PayloadSchemaType.KEYWORD)
        self._ensure_index("page", models.PayloadSchemaType.INTEGER)

    def _ensure_index(self, field: str, schema) -> None:
        """Create one payload index, tolerating "already exists".

        Qdrant has no create-if-absent for indexes and the error is not a
        distinct type, so the exception is swallowed at debug level. A genuine
        failure surfaces later as a slow query, not a wrong one.
        """
        try:
            self._client.create_payload_index(
                collection_name=self._collection, field_name=field, field_schema=schema
            )
        except Exception as exc:  # already-exists is not an error worth failing on
            log.debug("payload index %s not (re)created: %s", field, exc)

    def healthy(self) -> bool:
        """Is the collection reachable? Never raises; this backs `/readyz`."""
        try:
            self._client.get_collection(self._collection)
            return True
        except Exception:
            return False

    # -- tenancy -------------------------------------------------------------
    def _tenant_filter(
        self,
        ctx: TenantContext,
        *,
        label: str | None = None,
        doc_id: str | None = None,
        page: int | None = None,
    ) -> models.Filter:
        """Build a filter. The tenant term is not optional and has no bypass."""
        must: list[models.Condition] = [
            models.FieldCondition(key="user_id", match=models.MatchValue(value=ctx.user_id))
        ]
        if label is not None:
            must.append(models.FieldCondition(key="label", match=models.MatchValue(value=label)))
        if doc_id is not None:
            must.append(models.FieldCondition(key="doc_id", match=models.MatchValue(value=doc_id)))
        if page is not None:
            must.append(models.FieldCondition(key="page", match=models.MatchValue(value=page)))
        return models.Filter(must=must)

    # -- writes --------------------------------------------------------------
    def upsert_pages(
        self,
        ctx: TenantContext,
        *,
        doc_id: str,
        doc_name: str,
        label: str | None,
        page_count: int,
        pages: list[PageVectors],
    ) -> int:
        """Index a batch of pages and return how many points were written.

        Idempotent: point ids are derived from (tenant, doc, page), so a retry
        or a re-upload overwrites in place instead of duplicating. `wait=True`
        because the worker reports progress the client is polling for.
        """
        now = datetime.now(UTC).isoformat()
        points = [
            models.PointStruct(
                id=point_id(ctx.user_id, doc_id, page.page),
                vector={
                    VEC_FULL: page.full,
                    VEC_POOLED_ROWS: page.pooled_rows,
                    VEC_POOLED_COLS: page.pooled_cols,
                },
                payload={
                    "user_id": ctx.user_id,
                    "doc_id": doc_id,
                    "doc_name": doc_name,
                    "label": label,
                    "page": page.page,
                    "page_count": page_count,
                    "image_path": page.image_path,
                    "created_at": now,
                },
            )
            for page in pages
        ]
        self._client.upsert(collection_name=self._collection, points=points, wait=True)
        return len(points)

    def delete_document(self, ctx: TenantContext, doc_id: str) -> None:
        """Delete every page of one document. Tenant-filtered, so a wrong doc_id
        from another tenant deletes nothing rather than their data."""
        self._client.delete(
            collection_name=self._collection,
            points_selector=models.FilterSelector(filter=self._tenant_filter(ctx, doc_id=doc_id)),
            wait=True,
        )

    def delete_tenant(self, ctx: TenantContext) -> None:
        """Erase everything belonging to one tenant -- the offboarding path.

        Onboarding is a no-op (the first upload creates the tenant), so this is
        the only lifecycle operation a tenant has.
        """
        self._client.delete(
            collection_name=self._collection,
            points_selector=models.FilterSelector(filter=self._tenant_filter(ctx)),
            wait=True,
        )

    # -- reads ---------------------------------------------------------------
    def search(
        self,
        ctx: TenantContext,
        *,
        query_full: MultiVector,
        query_prefetch: MultiVector | None = None,
        top_k: int,
        label: str | None = None,
        doc_id: str | None = None,
    ) -> list[models.ScoredPoint]:
        """Two-stage retrieval: pooled prefetch, then full MaxSim rerank.

        `query_prefetch` lets an image query use its cheap 39-vector pooled form
        for the first stage; a 1031-vector query against every candidate is
        1031^2 dot products and does not need to run corpus-wide.
        """
        tenant = self._tenant_filter(ctx, label=label, doc_id=doc_id)
        prefetch_query = query_prefetch if query_prefetch is not None else query_full

        prefetch = None
        if self._settings.enable_prefetch:
            prefetch = [
                models.Prefetch(
                    query=prefetch_query,
                    using=name,
                    filter=tenant,
                    limit=self._settings.prefetch_k,
                )
                for name in (VEC_POOLED_ROWS, VEC_POOLED_COLS)
            ]

        response = self._client.query_points(
            collection_name=self._collection,
            prefetch=prefetch,
            query=query_full,
            using=VEC_FULL,
            query_filter=tenant,
            limit=top_k,
            with_payload=True,
            with_vectors=False,
            timeout=self._settings.search_timeout_s,
        )
        return response.points

    def list_documents(
        self, ctx: TenantContext, *, limit: int, offset: str | None = None
    ) -> tuple[list[dict], str | None]:
        """One point per document by scrolling only page 1.

        Qdrant has no DISTINCT, but every document has exactly one page-1 point,
        so filtering on it yields the document list directly -- and the integer
        index on `page` keeps that cheap.
        """
        records, next_offset = self._client.scroll(
            collection_name=self._collection,
            scroll_filter=self._tenant_filter(ctx, page=1),
            limit=limit,
            offset=offset,
            with_payload=True,
            with_vectors=False,
        )
        return [record.payload or {} for record in records], (
            str(next_offset) if next_offset is not None else None
        )

    def get_page_payload(self, ctx: TenantContext, doc_id: str, page: int) -> dict | None:
        """One page's payload, or None.

        Retrieval uses this as its authorisation check before serving an image:
        because the filter carries the tenant, another user's page is
        indistinguishable from one that does not exist.
        """
        records, _ = self._client.scroll(
            collection_name=self._collection,
            scroll_filter=self._tenant_filter(ctx, doc_id=doc_id, page=page),
            limit=1,
            with_payload=True,
            with_vectors=False,
        )
        return records[0].payload if records else None

    def count(self, ctx: TenantContext, *, doc_id: str | None = None) -> int:
        """Count this tenant's points, optionally within one document.

        `exact=True`: callers use zero/non-zero to decide 404 versus 204 and to
        flag duplicate uploads, where an estimate would be a wrong answer.
        """
        return self._client.count(
            collection_name=self._collection,
            count_filter=self._tenant_filter(ctx, doc_id=doc_id),
            exact=True,
        ).count


def _pooled_params() -> models.VectorParams:
    """Config for the two 39x128 pooled vectors: HNSW-indexed and RAM-resident.

    Unlike `colpali_full` these get a real HNSW graph, because they are the
    first stage that has to run corpus-wide.
    """
    return models.VectorParams(
        size=COLPALI_DIM,
        distance=models.Distance.COSINE,
        multivector_config=models.MultiVectorConfig(
            comparator=models.MultiVectorComparator.MAX_SIM
        ),
        datatype=models.Datatype.FLOAT16,
    )
