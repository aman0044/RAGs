"""SERVICE 4/4 -- ingestion: the write path.

Owns the document lifecycle (upload, list, delete) and the job records that make
a long ingest pollable. The actual pipeline runs in the companion worker
(`docrag.ingestion.worker`), which shares this module's code and image but not
its process: rendering and embedding a 200-page PDF takes far longer than any
sensible HTTP timeout, so the endpoint's job is to accept, persist, enqueue and
get out of the way.

Holds no model and no Qdrant client -- page embedding goes to colpali, indexing
goes to the vectorstore.
"""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from arq import create_pool
from arq.connections import RedisSettings
from fastapi import FastAPI
from fastapi.responses import JSONResponse

from docrag.core.config import get_settings
from docrag.core.schemas import ServiceHealth
from docrag.core.storage import LocalStorage
from docrag.ingestion.jobs import JobStore
from docrag.ingestion.routers import documents, jobs
from docrag.vectorstore.client import VectorStoreClient

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
log = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Open the Redis pool and the vectorstore client, and ensure the volume exists.

    Redis is the one hard dependency at startup: without a queue there is
    nowhere to put an accepted upload, so failing here is correct.
    """
    settings = get_settings()
    queue = await create_pool(RedisSettings.from_dsn(settings.redis_url))

    app.state.settings = settings
    app.state.store = VectorStoreClient(settings)
    app.state.storage = LocalStorage(settings)
    app.state.queue = queue
    app.state.jobs = JobStore(queue, settings.job_ttl_s, settings.job_stale_after_s)

    settings.pdf_dir.mkdir(parents=True, exist_ok=True)
    settings.page_dir.mkdir(parents=True, exist_ok=True)
    log.info("ingestion ready; vectorstore=%s", settings.vectorstore_url)

    yield

    await app.state.store.aclose()
    await queue.aclose()


app = FastAPI(title="docrag-ingestion", version="0.2.0", lifespan=lifespan)
app.include_router(documents.router)
app.include_router(jobs.router)


@app.get("/healthz", tags=["ops"])
async def healthz() -> dict[str, str]:
    """Liveness only: is the process serving?"""
    return {"status": "ok"}


@app.get("/readyz", tags=["ops"], response_model=ServiceHealth)
async def readyz() -> JSONResponse:
    """Readiness: can this instance accept an upload and get it queued?

    Notably this does *not* check colpali: only the worker needs the model, and
    an upload is still worth accepting while the GPU is restarting -- the job
    sits in the queue and drains when it comes back.
    """
    checks = {
        "vectorstore": await app.state.store.healthy(),
        "redis": await _redis_ok(app),
    }
    ready = all(checks.values())
    return JSONResponse(
        status_code=200 if ready else 503,
        content=ServiceHealth(
            status="ready" if ready else "not ready", service="ingestion", checks=checks
        ).model_dump(),
    )


async def _redis_ok(app: FastAPI) -> bool:
    """Can we still reach the queue? Never raises; this backs `/readyz`."""
    try:
        await app.state.queue.ping()
        return True
    except Exception:
        return False
