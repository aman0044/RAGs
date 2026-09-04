"""Request-scoped dependencies for the ingestion service.

The second public edge, and the *only* place ingestion constructs a
`TenantContext` -- same rule and same reason as `retrieval/deps.py`. The two are
deliberately separate files rather than a shared one: they are separate
deployables, and an OIDC swap should be reviewable per service.
"""

from __future__ import annotations

import secrets
from typing import Annotated

from arq.connections import ArqRedis
from fastapi import Depends, Header, HTTPException, Request, status

from docrag.core.config import Settings, get_settings
from docrag.core.ids import safe_segment
from docrag.core.storage import LocalStorage
from docrag.core.tenancy import TenantContext
from docrag.core.wire import API_KEY_HEADER, USER_ID_HEADER
from docrag.ingestion.jobs import JobStore
from docrag.vectorstore.client import VectorStoreClient


def settings_dep() -> Settings:
    """Settings as a dependency, so a test can override it per app."""
    return get_settings()


SettingsDep = Annotated[Settings, Depends(settings_dep)]


async def require_tenant(
    settings: SettingsDep,
    x_user_id: Annotated[str | None, Header(alias=USER_ID_HEADER)] = None,
    x_api_key: Annotated[str | None, Header(alias=API_KEY_HEADER)] = None,
) -> TenantContext:
    """Authenticate, then derive the tenant from the authenticated principal."""
    if settings.require_api_key:
        expected = settings.api_key or ""
        if not expected or not secrets.compare_digest(x_api_key or "", expected):
            raise HTTPException(
                status.HTTP_401_UNAUTHORIZED, f"invalid or missing {API_KEY_HEADER}"
            )

    if not x_user_id:
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, f"missing {USER_ID_HEADER}")
    try:
        # user_id becomes a filesystem path segment and a Qdrant filter value.
        safe_segment(x_user_id, what="user_id")
    except ValueError as exc:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, str(exc)) from exc

    return TenantContext(user_id=x_user_id)


TenantDep = Annotated[TenantContext, Depends(require_tenant)]


def store_dep(request: Request) -> VectorStoreClient:
    """The vectorstore client, built once in the lifespan.

    Per process rather than per request: it owns an httpx connection pool.
    """
    return request.app.state.store


def storage_dep(request: Request) -> LocalStorage:
    """The shared page volume, mounted read-write here."""
    return request.app.state.storage


def jobs_dep(request: Request) -> JobStore:
    """Job progress records in Redis -- what makes a long ingest pollable."""
    return request.app.state.jobs


def queue_dep(request: Request) -> ArqRedis:
    """The arq queue. Enqueueing is the only work an upload does synchronously."""
    return request.app.state.queue


StoreDep = Annotated[VectorStoreClient, Depends(store_dep)]
StorageDep = Annotated[LocalStorage, Depends(storage_dep)]
JobsDep = Annotated[JobStore, Depends(jobs_dep)]
QueueDep = Annotated[ArqRedis, Depends(queue_dep)]
