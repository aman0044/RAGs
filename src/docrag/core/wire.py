"""Header names shared across service boundaries.

Deliberately free of FastAPI and of any service import: both the servers that
*check* these headers and the clients that *send* them need the names, and the
clients must not transitively import a server's dependencies. Importing
`vectorstore.deps` from a client, for instance, would drag `qdrant_client` into
the retrieval and ingestion processes -- exactly the coupling this split exists
to remove.
"""

from __future__ import annotations

# --- public edge (retrieval, ingestion) ---
API_KEY_HEADER = "X-API-Key"
USER_ID_HEADER = "X-User-Id"

# --- service to service (colpali, vectorstore) ---
INTERNAL_TOKEN_HEADER = "X-Internal-Token"
# The tenant the calling service authenticated at the public edge. A header and
# never a body field: see vectorstore/schemas.py.
TENANT_HEADER = "X-Tenant-Id"
