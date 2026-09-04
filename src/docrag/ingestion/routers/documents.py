"""Document lifecycle: upload, list, delete.

The whole `/v1/documents` prefix is owned by this service. Page *images* are
served by retrieval under `/v1/pages`, so the two deployables never contend for
a path.
"""

from __future__ import annotations

import asyncio
import uuid
from typing import Annotated

from fastapi import APIRouter, File, Form, HTTPException, Response, UploadFile, status

from docrag.core.ids import compute_doc_id, safe_segment
from docrag.core.pdf import InvalidPDFError, page_count
from docrag.core.schemas import DocumentList, DocumentSummary
from docrag.ingestion.deps import (
    JobsDep,
    QueueDep,
    SettingsDep,
    StorageDep,
    StoreDep,
    TenantDep,
)
from docrag.ingestion.schemas import IngestAccepted
from docrag.vectorstore.client import VectorStoreError

router = APIRouter(prefix="/v1/documents", tags=["documents"])


@router.post("", status_code=status.HTTP_202_ACCEPTED, response_model=IngestAccepted)
async def upsert_document(
    tenant: TenantDep,
    settings: SettingsDep,
    storage: StorageDep,
    store: StoreDep,
    jobs: JobsDep,
    queue: QueueDep,
    file: Annotated[UploadFile, File(description="PDF to index")],
    label: Annotated[str | None, Form()] = None,
) -> IngestAccepted:
    """Accept a PDF and queue it for embedding.

    Returns immediately: rendering and embedding a multi-page PDF takes far
    longer than any sensible HTTP timeout.
    """
    data = await file.read()
    if not data:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_ENTITY, "empty upload")
    if len(data) > settings.max_upload_bytes:
        raise HTTPException(
            status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            f"upload exceeds {settings.max_upload_bytes} bytes",
        )

    # Validate before persisting, so a junk upload never occupies the volume.
    try:
        pages = await asyncio.to_thread(page_count, data)
    except InvalidPDFError as exc:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_ENTITY, f"not a readable PDF: {exc}")

    # Content-addressed: the same bytes from the same user always land on the
    # same points, so re-uploading overwrites in place instead of duplicating.
    doc_id = compute_doc_id(data)
    doc_name = file.filename or f"{doc_id}.pdf"
    try:
        already_indexed = await store.count(tenant, doc_id=doc_id) > 0
    except VectorStoreError as exc:
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, str(exc)) from exc

    await asyncio.to_thread(storage.put_pdf, tenant.user_id, doc_id, data)

    job_id = f"{tenant.user_id}:{uuid.uuid4().hex[:16]}"
    await jobs.create(job_id, doc_id=doc_id, doc_name=doc_name, pages_total=pages)
    await queue.enqueue_job(
        "ingest_document",
        _job_id=job_id,
        job_id=job_id,
        user_id=tenant.user_id,
        doc_id=doc_id,
        doc_name=doc_name,
        label=label,
    )

    return IngestAccepted(
        job_id=job_id, doc_id=doc_id, doc_name=doc_name, duplicate=already_indexed
    )


@router.get("", response_model=DocumentList)
async def list_documents(
    tenant: TenantDep,
    store: StoreDep,
    limit: int = 50,
    offset: str | None = None,
) -> DocumentList:
    """List this tenant's documents.

    A read on the write service: it is the natural companion to POST and DELETE,
    and keeping the whole `/v1/documents` collection on one host is worth more
    than routing it by verb.
    """
    limit = max(1, min(limit, 500))
    try:
        payloads, next_offset = await store.list_documents(tenant, limit=limit, offset=offset)
    except VectorStoreError as exc:
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, str(exc)) from exc

    return DocumentList(
        documents=[
            DocumentSummary(
                doc_id=payload["doc_id"],
                doc_name=payload.get("doc_name", ""),
                label=payload.get("label"),
                page_count=payload.get("page_count", 0),
                created_at=payload.get("created_at"),
            )
            for payload in payloads
        ],
        next_offset=next_offset,
    )


@router.delete("/{doc_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_document(
    tenant: TenantDep, store: StoreDep, storage: StorageDep, doc_id: str
) -> Response:
    """Remove a document from the index and the volume.

    404 for a document this tenant does not have, whether or not it exists for
    someone else. Index first, files second: an orphaned file is recoverable,
    an index entry pointing at nothing is a 410 for every future reader.
    """
    _validated(doc_id)
    try:
        if await store.count(tenant, doc_id=doc_id) == 0:
            raise HTTPException(status.HTTP_404_NOT_FOUND, "document not found")
        await store.delete_document(tenant, doc_id)
    except VectorStoreError as exc:
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, str(exc)) from exc
    await asyncio.to_thread(storage.delete_document, tenant.user_id, doc_id)
    return Response(status_code=status.HTTP_204_NO_CONTENT)


def _validated(doc_id: str) -> str:
    """Reject a doc_id that could escape a path segment, as a 400."""
    try:
        return safe_segment(doc_id, what="doc_id")
    except ValueError as exc:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, str(exc)) from exc
