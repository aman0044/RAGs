"""The authenticated principal.

Lives in core so the worker and the vectorstore can import it without pulling in
FastAPI.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class TenantContext:
    """Identifies whose data a request may touch.

    There are exactly four places a `TenantContext` may be constructed, and a
    test (tests/test_tenant_isolation.py) fails the build if a fifth appears:

    * `retrieval/deps.py` and `ingestion/deps.py` -- from the authenticated
      principal at the public edge (today an API key plus X-User-Id).
    * `vectorstore/deps.py` -- from the `X-Tenant-Id` header of a caller that
      has already presented the internal service token, i.e. a trusted service
      relaying a principal it authenticated itself.
    * `ingestion/worker/tasks.py` -- from the arq job payload, which
      `ingestion/routers/documents.py` wrote from an authenticated tenant. The
      queue is not a public input: nothing but the ingestion API can enqueue.

    Each of the latter two is a *relay* of an already-authenticated principal,
    and each is safe only because its channel is closed to the outside: the
    internal token for one, the private Redis queue for the other.

    Never build one from a request *body* field: that is the difference between
    a tenant filter and a suggestion.
    """

    user_id: str
