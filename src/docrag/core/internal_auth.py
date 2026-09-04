"""The service-to-service trust boundary.

colpali and vectorstore are internal: they hold the model and the only Qdrant
client respectively, and neither is published on a host port. A shared token is
what makes "the caller is a trusted docrag service" a checkable claim rather
than an assumption about network topology -- which matters most for the
vectorstore, because it takes its tenant from a header.

Imports FastAPI, so only the two internal service apps may import this.
"""

from __future__ import annotations

import secrets
from typing import Annotated

from fastapi import Header, HTTPException, status

from docrag.core.config import Settings, get_settings
from docrag.core.wire import INTERNAL_TOKEN_HEADER


def require_internal_token(
    x_internal_token: Annotated[str | None, Header(alias=INTERNAL_TOKEN_HEADER)] = None,
) -> None:
    """Reject any caller that is not another docrag service."""
    settings: Settings = get_settings()
    if not settings.require_internal_token:
        return
    expected = settings.internal_token or ""
    if not expected:
        # Failing closed: an internal service with no token configured would
        # otherwise accept anything that could reach its port.
        raise HTTPException(
            status.HTTP_500_INTERNAL_SERVER_ERROR,
            "DOCRAG_INTERNAL_TOKEN is not set on this service",
        )
    if not secrets.compare_digest(x_internal_token or "", expected):
        raise HTTPException(
            status.HTTP_401_UNAUTHORIZED, f"invalid or missing {INTERNAL_TOKEN_HEADER}"
        )
