"""Request-scoped dependencies for the retrieval service.

This is one of the two public edges, and the *only* place retrieval constructs
a `TenantContext`. Everything downstream takes it as an argument, so there is no
code path where a caller can name a tenant other than the one they
authenticated as.
"""

from __future__ import annotations

import secrets
from typing import Annotated

from fastapi import Depends, Header, HTTPException, Request, status

from docrag.colpali.client import ColpaliClient
from docrag.core.config import Settings, get_settings
from docrag.core.ids import safe_segment
from docrag.core.storage import LocalStorage
from docrag.core.tenancy import TenantContext
from docrag.core.wire import API_KEY_HEADER, USER_ID_HEADER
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
    """Authenticate, then derive the tenant from the authenticated principal.

    Today the principal is a header behind a shared key -- adequate for a local
    single-operator deployment, and deliberately the only place that has to
    change to become an OIDC `sub` claim. The invariant that must survive that
    swap: the tenant never comes from a request body.
    """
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

    Per process rather than per request: it owns an httpx connection pool, and
    rebuilding one per request would mean a fresh TCP handshake per search.
    """
    return request.app.state.store


def storage_dep(request: Request) -> LocalStorage:
    """The shared page volume. Read-only here: retrieval never writes one."""
    return request.app.state.storage


def colpali_dep(request: Request) -> ColpaliClient:
    """The colpali client, built once in the lifespan. See `store_dep`."""
    return request.app.state.colpali


StoreDep = Annotated[VectorStoreClient, Depends(store_dep)]
StorageDep = Annotated[LocalStorage, Depends(storage_dep)]
ColpaliDep = Annotated[ColpaliClient, Depends(colpali_dep)]
