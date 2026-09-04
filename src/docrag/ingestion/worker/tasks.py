"""Ingest pipeline: PDF -> page images -> colpali -> vectorstore.

This is the notebook's cell-16 loop, made restartable, tenant-scoped and
idempotent. Pages stream one batch at a time instead of materialising the whole
corpus in a dict.

Runs in its own process, not in the ingestion API: a 200-page PDF is minutes of
GPU work, and the endpoint that accepted it has long since returned 202.
"""

from __future__ import annotations

import asyncio
import logging
import traceback

from arq.worker import Retry
from PIL import Image

from docrag.colpali.client import ColpaliClient
from docrag.core.config import get_settings
from docrag.core.pdf import InvalidPDFError, iter_pages, page_count
from docrag.core.storage import LocalStorage
from docrag.core.tenancy import TenantContext
from docrag.ingestion.jobs import JobStore
from docrag.ingestion.schemas import JobState
from docrag.vectorstore.client import VectorStoreClient
from docrag.vectorstore.schemas import PackedPageVectors

log = logging.getLogger(__name__)


# Backoff between attempts, capped. Long enough for a colpali redeploy to
# finish, short enough that a client polling is not left guessing.
_MAX_RETRY_DEFER_S = 30


class PartialIndexError(RuntimeError):
    """Qdrant ended up holding fewer points than the document has pages."""


async def ingest_document(
    ctx: dict,
    *,
    job_id: str,
    user_id: str,
    doc_id: str,
    doc_name: str,
    label: str | None = None,
) -> dict:
    """Render, embed and index one document -- all of it, or none of it.

    The arq task. `user_id` comes from the job payload, which the ingestion API
    wrote from an authenticated tenant -- the queue is not a public input, so
    building a `TenantContext` from it is a relay, not a trust decision.

    **All-or-nothing.** If any page fails to render, embed or index, everything
    this document has written is removed -- its points in Qdrant and its
    rendered pages -- and the document is reported failed. A half-indexed
    document is worse than an absent one: retrieval would return some of its
    pages and silently miss the rest, and nothing in a hit tells the caller the
    document is incomplete.

    Three things enforce that:

    * every attempt begins by deleting whatever is already indexed for this
      doc_id, so no earlier attempt or hard crash can leave residue;
    * every upsert is checked against the number of pages sent, so a partial
      write is an error rather than a silent gap;
    * the final page count in Qdrant is verified against the PDF's page count
      before the job is called successful.

    Attempt bookkeeping matters to the client: a failed attempt with retries
    left reports RETRYING (rolled back, but the service is still working on it),
    and only the last one reports FAILED. An unreadable PDF skips retries
    entirely -- it will never parse, so re-rendering it burns GPU for nothing.
    """
    settings = get_settings()
    jobs: JobStore = ctx["jobs"]
    store: VectorStoreClient = ctx["store"]
    storage: LocalStorage = ctx["storage"]
    colpali: ColpaliClient = ctx["colpali"]
    tenant = TenantContext(user_id=user_id)

    attempt = int(ctx.get("job_try", 1))
    max_attempts = settings.worker_max_tries
    is_last_attempt = attempt >= max_attempts

    try:
        await jobs.update(
            job_id,
            state=JobState.RUNNING.value,
            attempt=attempt,
            max_attempts=max_attempts,
        )
        # Start from zero. A previous attempt that was rolled back leaves
        # nothing, but one killed mid-flight (SIGKILL, so no rollback ran) can
        # leave points behind -- and derived point ids would only overwrite the
        # pages this attempt reaches, leaving any extras from before.
        await store.delete_document(tenant, doc_id)

        pdf_bytes = await asyncio.to_thread(storage.get_pdf, user_id, doc_id)
        total = await asyncio.to_thread(page_count, pdf_bytes)
        await jobs.update(job_id, pages_total=total)

        done = 0
        batch: list[tuple[int, Image.Image, str]] = []

        # Rendering is blocking CPU work (~100-300ms/page at 150 dpi). Pulling
        # each page through a thread keeps it off the arq event loop that other
        # jobs share, while the generator still avoids holding the whole PDF's
        # images in memory.
        pages = iter_pages(pdf_bytes, settings.page_dpi)
        while (item := await asyncio.to_thread(next, pages, None)) is not None:
            page_number, image = item
            # Persist first: a page image on disk survives a colpali crash, and
            # a retry then skips re-rendering.
            image_path = await asyncio.to_thread(
                storage.put_page, user_id, doc_id, page_number, image
            )
            batch.append((page_number, image, image_path))

            if len(batch) >= settings.embed_batch_size:
                done += await _flush(store, colpali, tenant, batch, doc_id, doc_name, label, total)
                batch.clear()
                await jobs.update(job_id, pages_done=done)

        if batch:
            done += await _flush(store, colpali, tenant, batch, doc_id, doc_name, label, total)
            await jobs.update(job_id, pages_done=done)

        # Do not take the upserts' word for it: confirm Qdrant actually holds a
        # point per page before calling the document searchable. This is the
        # check that makes "every page is indexed" a fact rather than a hope.
        indexed = await store.count(tenant, doc_id=doc_id)
        if indexed != total:
            raise PartialIndexError(
                f"{doc_name}: Qdrant holds {indexed} of {total} pages after ingest"
            )

        await jobs.update(job_id, state=JobState.SUCCEEDED.value, pages_done=done)
        log.info("ingested %s (%s) for %s: %d pages", doc_name, doc_id, user_id, done)
        return {"doc_id": doc_id, "pages": done}

    except InvalidPDFError as exc:
        # Deterministic: it will never parse, so retrying only burns GPU. Roll
        # the source PDF away too and return rather than raise, so arq marks the
        # job done instead of scheduling attempts that cannot succeed.
        log.warning("unreadable PDF %s (%s) for %s: %s", doc_name, doc_id, user_id, exc)
        await _roll_back(store, storage, tenant, doc_id, drop_pdf=True)
        await jobs.update(
            job_id,
            state=JobState.FAILED.value,
            rolled_back=True,
            pages_done=0,
            error=f"invalid PDF: {exc}",
        )
        return {"doc_id": doc_id, "pages": 0, "failed": True, "rolled_back": True}

    except Exception as exc:
        log.exception(
            "ingest attempt %d/%d failed for %s/%s", attempt, max_attempts, user_id, doc_id
        )
        # Roll back before touching the record, so a client that polls the
        # instant it sees a terminal state never observes leftover pages.
        # The PDF survives unless this was the last attempt -- a retry needs it.
        await _roll_back(store, storage, tenant, doc_id, drop_pdf=is_last_attempt)
        await jobs.update(
            job_id,
            state=(JobState.FAILED if is_last_attempt else JobState.RETRYING).value,
            rolled_back=True,
            pages_done=0,
            error=f"{type(exc).__name__}: {exc}\n{traceback.format_exc(limit=3)}",
        )
        if is_last_attempt:
            raise

        # `raise Retry`, not `raise exc`. arq only re-runs a job for Retry,
        # RetryJob or cancellation -- a plain exception lands in its terminal
        # branch (`finish = True`). Re-raising the original would therefore
        # leave the record at RETRYING with no retry ever coming, which is
        # exactly the bug this line exists to avoid.
        defer_s = min(_MAX_RETRY_DEFER_S, 2**attempt)
        log.info(
            "scheduling attempt %d/%d for %s in %ds", attempt + 1, max_attempts, doc_id, defer_s
        )
        raise Retry(defer=defer_s) from exc


async def _roll_back(
    store: VectorStoreClient,
    storage: LocalStorage,
    tenant: TenantContext,
    doc_id: str,
    *,
    drop_pdf: bool,
) -> None:
    """Remove everything this document has written. Never raises.

    Called from an exception handler, so a failure here must not replace the
    error that caused the rollback -- that error is what the client needs to
    see. Both steps are logged loudly instead, because a rollback that did not
    complete is the one case where a document can still be partially indexed.
    """
    try:
        await store.delete_document(tenant, doc_id)
    except Exception:
        log.exception(
            "ROLLBACK INCOMPLETE: could not delete points for %s/%s; the document "
            "may still be partially searchable",
            tenant.user_id,
            doc_id,
        )

    try:
        if drop_pdf:
            await asyncio.to_thread(storage.delete_document, tenant.user_id, doc_id)
        else:
            # Keep the source: the next attempt has to re-render from it.
            await asyncio.to_thread(storage.delete_pages, tenant.user_id, doc_id)
    except Exception:
        log.exception(
            "ROLLBACK INCOMPLETE: could not delete files for %s/%s", tenant.user_id, doc_id
        )


async def _flush(
    store: VectorStoreClient,
    colpali: ColpaliClient,
    tenant: TenantContext,
    batch: list[tuple],
    doc_id: str,
    doc_name: str,
    label: str | None,
    page_count_total: int,
) -> int:
    """Embed one batch of rendered pages and index it. Returns pages written.

    Raises `PartialIndexError` if the vectorstore reports fewer points written
    than pages sent, so the caller can roll the whole document back.

    The packed float16 arrays go from colpali to the vectorstore untouched --
    see the comment below for why decoding here would be pure waste.
    """
    images = [item[1] for item in batch]
    embeddings = await colpali.embed_pages(images)

    # The packed float16 arrays go from colpali to the vectorstore untouched.
    # Decoding here would cost ~3 MB of Python lists per page and then re-encode
    # on the way out; the vectorstore decodes once, next to the Qdrant call.
    pages = [
        PackedPageVectors(
            page=page_number,
            full=embedding.full,
            pooled_rows=embedding.pooled_rows,
            pooled_cols=embedding.pooled_cols,
            image_path=image_path,
        )
        for (page_number, _image, image_path), embedding in zip(batch, embeddings, strict=True)
    ]
    upserted = await store.upsert_pages(
        tenant,
        doc_id=doc_id,
        doc_name=doc_name,
        label=label,
        page_count=page_count_total,
        pages=pages,
    )
    # A short write is a gap in the document, and every gap has to fail the
    # whole ingest -- silently indexing 3 of 4 pages is exactly the state
    # all-or-nothing exists to prevent.
    if upserted != len(pages):
        raise PartialIndexError(
            f"upsert wrote {upserted} of {len(pages)} pages (pages {[page.page for page in pages]})"
        )
    return upserted
