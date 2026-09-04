"""Request-scoped dependencies for the vectorstore service.

This is the *only* place inside this service a `TenantContext` is constructed,
and it is built from a header, never a body -- see `vectorstore/schemas.py` for
why that distinction is load-bearing.
"""

from __future__ import annotations

from typing import Annotated

from fastapi import Depends, Header, HTTPException, Request, status

from docrag.core.config import Settings, get_settings
from docrag.core.ids import safe_segment
from docrag.core.tenancy import TenantContext
from docrag.core.wire import TENANT_HEADER
from docrag.vectorstore.repo import QdrantRepo


def settings_dep() -> Settings:
    """Settings as a dependency, so a test can override it per app."""
    return get_settings()


SettingsDep = Annotated[Settings, Depends(settings_dep)]


async def require_tenant(
    x_tenant_id: Annotated[str | None, Header(alias=TENANT_HEADER)] = None,
) -> TenantContext:
    """Take the tenant from the header of an already-authenticated caller.

    The internal token (checked app-wide) establishes that the caller is a
    docrag service; this header carries the principal that service authenticated
    at the public edge. Relaying it is safe precisely because the token check
    makes the relay trusted -- an unauthenticated caller never gets this far.
    """
    if not x_tenant_id:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, f"missing {TENANT_HEADER}")
    try:
        # Mirrors the edge's own validation: this value becomes a Qdrant filter
        # value, and defence in depth costs one regex.
        safe_segment(x_tenant_id, what="tenant id")
    except ValueError as exc:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, str(exc)) from exc
    return TenantContext(user_id=x_tenant_id)


TenantDep = Annotated[TenantContext, Depends(require_tenant)]


def repo_dep(request: Request) -> QdrantRepo:
    """The process-wide repository, built once in the lifespan.

    One client per process, not per request: it holds a connection pool, and
    this service exists precisely so that there is only ever one of them.
    """
    return request.app.state.repo


RepoDep = Annotated[QdrantRepo, Depends(repo_dep)]
