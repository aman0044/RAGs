"""Retrieval: text query or image query, one shared core."""

from __future__ import annotations

import time
from typing import Annotated, Literal

from fastapi import APIRouter, File, Form, HTTPException, UploadFile, status

from docrag.colpali.client import ColpaliError
from docrag.core.config import Settings
from docrag.core.schemas import PackedArray
from docrag.core.tenancy import TenantContext
from docrag.retrieval.deps import ColpaliDep, SettingsDep, StoreDep, TenantDep
from docrag.retrieval.schemas import SearchHit, SearchResponse, TextSearchRequest
from docrag.vectorstore.client import VectorStoreClient, VectorStoreError
from docrag.vectorstore.schemas import ScoredPage

router = APIRouter(prefix="/v1/search", tags=["search"])


@router.post("/text", response_model=SearchResponse)
async def search_text(
    request: TextSearchRequest,
    tenant: TenantDep,
    settings: SettingsDep,
    store: StoreDep,
    colpali: ColpaliDep,
) -> SearchResponse:
    """Find pages matching a text query.

    Two hops, no local compute: colpali embeds the query, the vectorstore scores
    it. An unreachable dependency is a 503, not a 500 -- the request is fine,
    the stack is not.
    """
    try:
        response = await colpali.embed_queries([request.query])
    except ColpaliError as exc:
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, str(exc)) from exc

    # A text query is ~20 vectors: cheap enough to drive both stages directly.
    return await _run(
        store,
        tenant,
        settings,
        query_full=response.embeddings[0],
        query_prefetch=None,
        top_k=request.top_k,
        label=request.label,
        doc_id=request.doc_id,
        kind="text",
    )


@router.post("/image", response_model=SearchResponse)
async def search_image(
    tenant: TenantDep,
    settings: SettingsDep,
    store: StoreDep,
    colpali: ColpaliDep,
    file: Annotated[UploadFile, File(description="image to search with")],
    top_k: Annotated[int | None, Form()] = None,
    label: Annotated[str | None, Form()] = None,
    doc_id: Annotated[str | None, Form()] = None,
) -> SearchResponse:
    """Find pages that look like the uploaded image.

    ColPali embeds a query image exactly as it embeds a page, so this is a
    1031-vector query. Against 1031-vector documents that is 1031^2 dot products
    per candidate, so the prefetch stage uses the 39-vector pooled form and only
    the survivors get the full comparison.
    """
    data = await file.read()
    if not data:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_ENTITY, "empty upload")

    try:
        embedding = await colpali.embed_query_image(data, file.filename or "query.png")
    except ColpaliError as exc:
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, str(exc)) from exc

    return await _run(
        store,
        tenant,
        settings,
        query_full=embedding.full,
        query_prefetch=embedding.pooled_rows,
        top_k=top_k,
        label=label,
        doc_id=doc_id,
        kind="image",
    )


async def _run(
    store: VectorStoreClient,
    tenant: TenantContext,
    settings: Settings,
    *,
    query_full: PackedArray,
    query_prefetch: PackedArray | None,
    top_k: int | None,
    label: str | None,
    doc_id: str | None,
    kind: Literal["text", "image"],
) -> SearchResponse:
    """Shared tail of both search routes: clamp, dispatch, time, shape.

    `top_k` is clamped to `max_top_k` here so neither route can be the one that
    forgets. `took_ms` covers the vectorstore round trip only, not the embedding
    that preceded it.
    """
    limit = min(top_k or settings.default_top_k, settings.max_top_k)
    started = time.perf_counter()
    # The query vectors are relayed exactly as colpali packed them: this service
    # never decodes a multivector, which is what keeps the extra hop cheap.
    try:
        points = await store.search(
            tenant,
            query_full=query_full,
            query_prefetch=query_prefetch,
            top_k=limit,
            label=label,
            doc_id=doc_id,
        )
    except VectorStoreError as exc:
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, str(exc)) from exc

    return SearchResponse(
        query_kind=kind,
        top_k=limit,
        took_ms=int((time.perf_counter() - started) * 1000),
        hits=[_to_hit(point) for point in points],
    )


def _to_hit(point: ScoredPage) -> SearchHit:
    """Shape one scored point into a public hit, with a fetchable image URL.

    Payload fields are read defensively: a point written by an older schema
    should degrade to an empty label, not 500 the whole search.
    """
    payload = point.payload
    doc_id = payload.get("doc_id", "")
    page = payload.get("page", 0)
    return SearchHit(
        doc_id=doc_id,
        doc_name=payload.get("doc_name", ""),
        page=page,
        label=payload.get("label"),
        score=point.score,
        image_url=f"/v1/pages/{doc_id}/{page}/image",
    )
