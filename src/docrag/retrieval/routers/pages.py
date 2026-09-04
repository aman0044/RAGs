"""Serving rendered page images.

Under `/v1/pages` rather than `/v1/documents/...`: `/v1/documents` belongs to
the ingestion service, and two services answering different verbs on one path
prefix is not something a reverse proxy should have to disentangle.
"""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, status
from fastapi.responses import FileResponse

from docrag.core.ids import safe_segment
from docrag.retrieval.deps import StorageDep, StoreDep, TenantDep
from docrag.vectorstore.client import VectorStoreError

router = APIRouter(prefix="/v1/pages", tags=["pages"])


@router.get("/{doc_id}/{page}/image")
async def get_page_image(
    tenant: TenantDep, store: StoreDep, storage: StorageDep, doc_id: str, page: int
) -> FileResponse:
    """Serve a rendered page.

    The vectorstore lookup is the authorisation check: the tenant filter means
    another user's document is indistinguishable from one that does not exist.
    The image bytes come off the shared volume, which ingestion writes and this
    service only ever reads.
    """
    _validated(doc_id)
    try:
        payload = await store.get_page_payload(tenant, doc_id, page)
    except VectorStoreError as exc:
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, str(exc)) from exc
    if payload is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "page not found")

    path = storage.page_path(tenant.user_id, doc_id, page)
    if path is None:
        raise HTTPException(
            status.HTTP_410_GONE, "page is indexed but its image is missing from storage"
        )
    return FileResponse(path)


def _validated(doc_id: str) -> str:
    """Reject a doc_id that could escape a path segment, as a 400.

    Runs before the lookup, because this value reaches the filesystem.
    """
    try:
        return safe_segment(doc_id, what="doc_id")
    except ValueError as exc:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, str(exc)) from exc
