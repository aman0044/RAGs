"""SERVICE 1/4 -- colpali: the only process that loads the model.

Holds no Qdrant client, no storage handle and no tenant concept: it takes images
or text in and returns vectors. That is the whole reason exactly one copy of a
~6 GB model is resident on the GPU no matter how many API replicas run.
"""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import APIRouter, Depends, FastAPI, File, HTTPException, UploadFile, status

from docrag.colpali.model import ColPaliEmbedder, ModelNotReadyError
from docrag.colpali.schemas import (
    ColpaliHealth,
    EmbedPagesResponse,
    EmbedTextRequest,
    EmbedTextResponse,
    PageEmbedding,
)
from docrag.core.config import get_settings
from docrag.core.images import load_query_image
from docrag.core.internal_auth import require_internal_token

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
log = logging.getLogger(__name__)

embedder: ColPaliEmbedder | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load the model before the first request and hold it for the process's life.

    The model is a module global rather than `app.state` because it is a
    process-wide singleton: uvicorn runs one worker here on purpose, and a
    second copy would be a second 6 GB of VRAM.
    """
    global embedder
    settings = get_settings()
    embedder = ColPaliEmbedder(settings)
    # Blocking and slow (~30-60s from a warm HF cache). Doing it here means the
    # container is not "ready" until the weights are genuinely resident.
    embedder.load()
    yield
    embedder = None


app = FastAPI(title="docrag-colpali", version="0.2.0", lifespan=lifespan)

# The guard goes on a router, NOT on the app: FastAPI *merges* app-level
# dependencies into every route, and `dependencies=[]` on a route does not
# cancel them. Mounting the guard app-wide therefore also gated /healthz, which
# docker's healthcheck calls with no token -- so the container never became
# healthy and retrieval reported colpali down while the model sat loaded on the
# GPU. Keeping /healthz on the bare app is what actually makes it public.
embed = APIRouter(prefix="/embed", tags=["embed"], dependencies=[Depends(require_internal_token)])


def _require_embedder() -> ColPaliEmbedder:
    """Return the loaded model, or 503 if the weights are not resident yet.

    Startup is slow enough (~30-60s) that requests can genuinely arrive before
    the model exists, so every route funnels through this rather than assuming.
    """
    if embedder is None or not embedder.ready:
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, "model not loaded")
    return embedder


@app.get("/healthz", response_model=ColpaliHealth, tags=["ops"])
async def healthz() -> ColpaliHealth:
    """Liveness *and* GPU residency, because the container healthcheck reads it.

    Deliberately outside the token-guarded router: docker's healthcheck has no
    token, and the only thing disclosed is which model is loaded, on a port with
    no host mapping beyond loopback.
    """
    try:
        return _require_embedder().health()
    except ModelNotReadyError as exc:
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, str(exc)) from exc


@embed.post("/pages", response_model=EmbedPagesResponse)
async def embed_pages(files: list[UploadFile] = File(...)) -> EmbedPagesResponse:
    """Document-side embedding: full multivector + pooled summaries per image."""
    model = _require_embedder()
    images = []
    for upload in files:
        try:
            images.append(load_query_image(await upload.read()))
        except ValueError as exc:
            raise HTTPException(
                status.HTTP_422_UNPROCESSABLE_ENTITY, f"{upload.filename}: {exc}"
            ) from exc
    if not images:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_ENTITY, "no images supplied")

    return EmbedPagesResponse(pages=await model.embed_pages(images))


@embed.post("/queries", response_model=EmbedTextResponse)
async def embed_queries(request: EmbedTextRequest) -> EmbedTextResponse:
    """Query-side embedding: one multivector per text, no pooled form.

    Pooling is a document-side compression; a query is ~20 vectors already.
    """
    model = _require_embedder()
    return EmbedTextResponse(embeddings=await model.embed_texts(request.texts))


@embed.post("/query_image", response_model=PageEmbedding)
async def embed_query_image(file: UploadFile = File(...)) -> PageEmbedding:
    """Image-as-query.

    Returns the pooled forms too: a 1031-vector query is 1031^2 dot products per
    candidate, so the caller uses the 39-vector pooled form for the prefetch
    stage and the full one only to rerank.
    """
    model = _require_embedder()
    try:
        image = load_query_image(await file.read())
    except ValueError as exc:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_ENTITY, str(exc)) from exc

    pages = await model.embed_pages([image])
    return pages[0]


app.include_router(embed)
