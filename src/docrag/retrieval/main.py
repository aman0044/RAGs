"""SERVICE 3/4 -- retrieval: the read path.

Holds no model (query embedding goes to colpali) and no Qdrant client (search
goes to the vectorstore). What it does own is the read-only view of a tenant's
corpus: search, and the page images that search results point at.

Writes live in the ingestion service. The two are split because they scale on
different axes -- retrieval is latency-bound on a query the user is waiting for,
ingestion is throughput-bound on a queue nobody is watching -- and because a
service with no write path cannot be the one that corrupts the index.
"""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.responses import JSONResponse

from docrag.colpali.client import ColpaliClient
from docrag.core.config import get_settings
from docrag.core.schemas import ServiceHealth
from docrag.core.storage import LocalStorage
from docrag.retrieval.routers import pages, search
from docrag.vectorstore.client import VectorStoreClient

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
log = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Open the two service clients and hold them for the process's life.

    Nothing here can fail on a cold stack: both clients are lazy, so retrieval
    starts even while colpali is still loading weights and reports the wait
    through `/readyz` instead of crash-looping.
    """
    settings = get_settings()
    app.state.settings = settings
    app.state.store = VectorStoreClient(settings)
    app.state.storage = LocalStorage(settings)
    app.state.colpali = ColpaliClient(settings)
    log.info(
        "retrieval ready; vectorstore=%s colpali=%s", settings.vectorstore_url, settings.colpali_url
    )
    yield
    await app.state.colpali.aclose()
    await app.state.store.aclose()


app = FastAPI(title="docrag-retrieval", version="0.2.0", lifespan=lifespan)
app.include_router(search.router)
app.include_router(pages.router)


@app.get("/healthz", tags=["ops"])
async def healthz() -> dict[str, str]:
    """Liveness only: is the process serving?"""
    return {"status": "ok"}


@app.get("/readyz", tags=["ops"], response_model=ServiceHealth)
async def readyz() -> JSONResponse:
    """Readiness: can this instance actually serve a search?

    Checks colpali's GPU residency, not just its liveness -- a model offloaded
    to CPU answers 200 while running about 100x slower, which is the failure
    mode most likely to reach production unnoticed.
    """
    checks = {
        "vectorstore": await app.state.store.healthy(),
        "colpali": await app.state.colpali.healthy(),
    }
    ready = all(checks.values())
    return JSONResponse(
        status_code=200 if ready else 503,
        content=ServiceHealth(
            status="ready" if ready else "not ready", service="retrieval", checks=checks
        ).model_dump(),
    )
