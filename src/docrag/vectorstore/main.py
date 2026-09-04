"""SERVICE 2/4 -- vectorstore: the only process that holds a Qdrant client.

Why a service and not a library: `QdrantRepo._tenant_filter` is the entire
security boundary of a single shared collection, and a boundary enforced by "the
only module that imports the client" is weaker when two other processes import
that module. Here it is enforced by process isolation -- retrieval and ingestion
cannot construct an unfiltered query because they have no client to construct it
with, and cannot reach Qdrant because it is not published to them.

The cost is one HTTP hop on the ingest path. It is affordable because vectors
cross it as packed float16 (~264 KB/page) and because this is where the
synchronous Qdrant client's `asyncio.to_thread` wrapping now lives, which took
those threads out of the API processes entirely.
"""

from __future__ import annotations

import asyncio
import logging
from contextlib import asynccontextmanager

from fastapi import APIRouter, Depends, FastAPI, HTTPException, Response, status
from fastapi.responses import JSONResponse

from docrag.core.codec import to_multivector
from docrag.core.config import get_settings
from docrag.core.ids import safe_segment
from docrag.core.internal_auth import require_internal_token
from docrag.core.schemas import ServiceHealth
from docrag.vectorstore.deps import RepoDep, SettingsDep, TenantDep
from docrag.vectorstore.repo import PageVectors, QdrantRepo
from docrag.vectorstore.schemas import (
    CountResponse,
    PagePayloadResponse,
    PayloadPage,
    SearchPagesRequest,
    SearchPagesResponse,
    ScoredPage,
    UpsertPagesRequest,
    UpsertPagesResponse,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
log = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Open the one Qdrant client in the stack and bootstrap the collection.

    Doing it here means the collection is created by whoever owns the store,
    once, instead of racing between an API process and a worker.
    """
    settings = get_settings()
    repo = QdrantRepo.from_settings(settings)
    # Collection bootstrap belongs to whoever owns the store, so it happens once
    # here instead of racing between an API and a worker. Idempotent.
    repo.ensure_collection()
    app.state.settings = settings
    app.state.repo = repo
    log.info("vectorstore ready; collection=%s", settings.collection_name)
    yield
    repo.close()


app = FastAPI(title="docrag-vectorstore", version="0.2.0", lifespan=lifespan)

router = APIRouter(
    prefix="/internal",
    tags=["vectorstore"],
    dependencies=[Depends(require_internal_token)],
)


# -- writes ------------------------------------------------------------------
@router.post("/pages/upsert", response_model=UpsertPagesResponse)
async def upsert_pages(
    request: UpsertPagesRequest, tenant: TenantDep, repo: RepoDep
) -> UpsertPagesResponse:
    """Index a batch of pages. Idempotent: point ids are derived, not counted."""
    try:
        pages = [
            PageVectors(
                page=page.page,
                full=to_multivector(page.full),
                pooled_rows=to_multivector(page.pooled_rows),
                pooled_cols=to_multivector(page.pooled_cols),
                image_path=page.image_path,
            )
            for page in request.pages
        ]
    except ValueError as exc:  # a malformed PackedArray
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_ENTITY, str(exc)) from exc

    upserted = await asyncio.to_thread(
        repo.upsert_pages,
        tenant,
        doc_id=_validated(request.doc_id),
        doc_name=request.doc_name,
        label=request.label,
        page_count=request.page_count,
        pages=pages,
    )
    return UpsertPagesResponse(upserted=upserted)


@router.delete("/documents/{doc_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_document(doc_id: str, tenant: TenantDep, repo: RepoDep) -> Response:
    """Delete every page of one document.

    204 whether or not it existed: the caller checks `count` first when it needs
    to distinguish, and a delete that reports absence would leak existence.
    """
    await asyncio.to_thread(repo.delete_document, tenant, _validated(doc_id))
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.delete("/tenant", status_code=status.HTTP_204_NO_CONTENT)
async def delete_tenant(tenant: TenantDep, repo: RepoDep) -> Response:
    """Erase everything belonging to the calling tenant."""
    await asyncio.to_thread(repo.delete_tenant, tenant)
    return Response(status_code=status.HTTP_204_NO_CONTENT)


# -- reads -------------------------------------------------------------------
@router.post("/pages/search", response_model=SearchPagesResponse)
async def search_pages(
    request: SearchPagesRequest, tenant: TenantDep, settings: SettingsDep, repo: RepoDep
) -> SearchPagesResponse:
    """Two-stage retrieval: pooled prefetch, then full-MaxSim rerank.

    This is where the packed query vectors are decoded -- the only decode on the
    read path. `top_k` is clamped again here even though the edge clamps it,
    because this service must be safe for any internal caller.
    """
    try:
        query_full = to_multivector(request.query_full)
        query_prefetch = (
            to_multivector(request.query_prefetch) if request.query_prefetch is not None else None
        )
    except ValueError as exc:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_ENTITY, str(exc)) from exc

    points = await asyncio.to_thread(
        repo.search,
        tenant,
        query_full=query_full,
        query_prefetch=query_prefetch,
        top_k=min(request.top_k, settings.max_top_k),
        label=request.label,
        doc_id=_validated(request.doc_id) if request.doc_id else None,
    )
    return SearchPagesResponse(
        points=[ScoredPage(score=point.score, payload=point.payload or {}) for point in points]
    )


@router.get("/documents", response_model=PayloadPage)
async def list_documents(
    tenant: TenantDep, repo: RepoDep, limit: int = 50, offset: str | None = None
) -> PayloadPage:
    """One page of this tenant's documents, as raw payloads plus a cursor.

    Unshaped on purpose: the caller owns its own public schema, and this service
    should not have to change when that schema does.
    """
    payloads, next_offset = await asyncio.to_thread(
        repo.list_documents, tenant, limit=max(1, min(limit, 500)), offset=offset
    )
    return PayloadPage(payloads=payloads, next_offset=next_offset)


@router.get("/documents/{doc_id}/pages/{page}", response_model=PagePayloadResponse)
async def get_page_payload(
    doc_id: str, page: int, tenant: TenantDep, repo: RepoDep
) -> PagePayloadResponse:
    """The payload for one page, or 404.

    Callers use this as an authorisation check before serving a page image: the
    tenant filter means another tenant's page is indistinguishable from one that
    does not exist.
    """
    payload = await asyncio.to_thread(repo.get_page_payload, tenant, _validated(doc_id), page)
    if payload is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "page not found")
    return PagePayloadResponse(payload=payload)


@router.get("/count", response_model=CountResponse)
async def count(tenant: TenantDep, repo: RepoDep, doc_id: str | None = None) -> CountResponse:
    """Count this tenant's indexed points, optionally within one document.

    Ingestion drives its 404-versus-204 and duplicate-flag decisions off this,
    so it is exact rather than estimated.
    """
    total = await asyncio.to_thread(
        repo.count, tenant, doc_id=None if doc_id is None else _validated(doc_id)
    )
    return CountResponse(count=total)


app.include_router(router)


# -- ops ---------------------------------------------------------------------
@app.get("/healthz", tags=["ops"])
async def healthz() -> dict[str, str]:
    """Liveness only: is the process serving?"""
    return {"status": "ok"}


@app.get("/readyz", tags=["ops"], response_model=ServiceHealth)
async def readyz() -> JSONResponse:
    """Readiness: is the collection actually reachable?"""
    ok = await asyncio.to_thread(app.state.repo.healthy)
    return JSONResponse(
        status_code=200 if ok else 503,
        content=ServiceHealth(
            status="ready" if ok else "not ready",
            service="vectorstore",
            checks={"qdrant": ok},
        ).model_dump(),
    )


def _validated(doc_id: str) -> str:
    """Reject a doc_id that could escape a path segment, as a 400.

    Redundant with the public edge's own check, and kept anyway: this service
    trusts its callers to be docrag services, not to be bug-free.
    """
    try:
        return safe_segment(doc_id, what="doc_id")
    except ValueError as exc:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, str(exc)) from exc
