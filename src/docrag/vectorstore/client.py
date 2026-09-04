"""HTTP client for the vectorstore service.

Mirrors `QdrantRepo`'s method surface so retrieval and ingestion read the same
as they did when the repository was a library -- except every call is now async,
which removed the `asyncio.to_thread` wrapping the synchronous Qdrant client
used to force on both API processes.

`PackedArray` values are relayed untouched: whatever colpali produced goes
straight onto the wire, and the vectorstore is the only place it is decoded.
"""

from __future__ import annotations

import httpx

from docrag.core.config import Settings
from docrag.core.schemas import PackedArray
from docrag.core.tenancy import TenantContext
from docrag.core.wire import INTERNAL_TOKEN_HEADER, TENANT_HEADER
from docrag.vectorstore.schemas import (
    CountResponse,
    PackedPageVectors,
    PagePayloadResponse,
    PayloadPage,
    ScoredPage,
    SearchPagesRequest,
    SearchPagesResponse,
    UpsertPagesRequest,
    UpsertPagesResponse,
)


class VectorStoreError(RuntimeError):
    """The vectorstore was unreachable, or answered with an error status."""


class VectorStoreClient:
    """Async client for the vectorstore service.

    Mirrors `QdrantRepo`'s method surface, so a call site reads the same as it
    did when the repository was a library.
    """

    def __init__(self, settings: Settings, client: httpx.AsyncClient | None = None) -> None:
        """Bind to the configured vectorstore service.

        `client` is injectable so a caller can share one connection pool, or a
        test can substitute a transport; only a client we created is closed by
        `aclose`.
        """
        self._base_url = settings.vectorstore_url.rstrip("/")
        self._timeout = settings.vectorstore_timeout_s
        self._token = settings.internal_token or ""
        self._client = client or httpx.AsyncClient(timeout=self._timeout)
        self._owns_client = client is None

    async def aclose(self) -> None:
        """Release the connection pool, unless the caller supplied it."""
        if self._owns_client:
            await self._client.aclose()

    def _headers(self, tenant: TenantContext) -> dict[str, str]:
        """The tenant goes in a header, never a body. See vectorstore/schemas.py."""
        return {INTERNAL_TOKEN_HEADER: self._token, TENANT_HEADER: tenant.user_id}

    async def healthy(self) -> bool:
        """Can the vectorstore reach its collection?

        Probes `/readyz`, not `/healthz`: a serving process with an unreachable
        Qdrant is exactly the state this check exists to catch. Never raises.
        """
        try:
            response = await self._client.get(f"{self._base_url}/readyz", timeout=5)
        except httpx.HTTPError:
            return False
        return response.status_code == 200

    # -- writes --------------------------------------------------------------
    async def upsert_pages(
        self,
        tenant: TenantContext,
        *,
        doc_id: str,
        doc_name: str,
        label: str | None,
        page_count: int,
        pages: list[PackedPageVectors],
    ) -> int:
        """Index a batch of pages and return how many points were written.

        `pages` carries `PackedArray`s straight from colpali. Do not decode them
        on the way in: the vectorstore decodes once, next to the client call.
        """
        request = UpsertPagesRequest(
            doc_id=doc_id,
            doc_name=doc_name,
            label=label,
            page_count=page_count,
            pages=pages,
        )
        response = await self._request(
            "POST", "/internal/pages/upsert", tenant, json=request.model_dump()
        )
        return UpsertPagesResponse.model_validate(response.json()).upserted

    async def delete_document(self, tenant: TenantContext, doc_id: str) -> None:
        """Delete every page of one document. Callers check `count` first for 404."""
        await self._request("DELETE", f"/internal/documents/{doc_id}", tenant)

    async def delete_tenant(self, tenant: TenantContext) -> None:
        """Erase everything belonging to this tenant. No route exposes this yet."""
        await self._request("DELETE", "/internal/tenant", tenant)

    # -- reads ---------------------------------------------------------------
    async def search(
        self,
        tenant: TenantContext,
        *,
        query_full: PackedArray,
        query_prefetch: PackedArray | None = None,
        top_k: int,
        label: str | None = None,
        doc_id: str | None = None,
    ) -> list[ScoredPage]:
        """Two-stage retrieval: pooled prefetch, then full-MaxSim rerank.

        Pass `query_prefetch` for an image query so the cheap 39-vector form
        drives the first stage; omit it for text, where the ~20-vector query is
        cheap enough to drive both. Scores are raw MaxSim sums and so are not
        comparable between the two.
        """
        request = SearchPagesRequest(
            query_full=query_full,
            query_prefetch=query_prefetch,
            top_k=top_k,
            label=label,
            doc_id=doc_id,
        )
        response = await self._request(
            "POST", "/internal/pages/search", tenant, json=request.model_dump()
        )
        return SearchPagesResponse.model_validate(response.json()).points

    async def list_documents(
        self, tenant: TenantContext, *, limit: int, offset: str | None = None
    ) -> tuple[list[dict], str | None]:
        """One page of this tenant's documents, plus the cursor for the next.

        Returns raw payloads for the caller to shape into its own model -- the
        vectorstore has no opinion about anyone's public schema.
        """
        params: dict[str, str | int] = {"limit": limit}
        if offset is not None:
            params["offset"] = offset
        response = await self._request("GET", "/internal/documents", tenant, params=params)
        page = PayloadPage.model_validate(response.json())
        return page.payloads, page.next_offset

    async def get_page_payload(self, tenant: TenantContext, doc_id: str, page: int) -> dict | None:
        """One page's payload, or None if this tenant has no such page.

        A 404 is a legitimate answer here, not a failure, so it is the one
        status this client translates instead of raising on.
        """
        response = await self._request(
            "GET", f"/internal/documents/{doc_id}/pages/{page}", tenant, allow_404=True
        )
        if response.status_code == 404:
            return None
        return PagePayloadResponse.model_validate(response.json()).payload

    async def count(self, tenant: TenantContext, *, doc_id: str | None = None) -> int:
        """Count this tenant's points, optionally within one document.

        Callers use zero/non-zero to decide 404 versus 204, and to flag an
        upload as a duplicate.
        """
        params = {} if doc_id is None else {"doc_id": doc_id}
        response = await self._request("GET", "/internal/count", tenant, params=params)
        return CountResponse.model_validate(response.json()).count

    # -- transport -----------------------------------------------------------
    async def _request(
        self,
        method: str,
        path: str,
        tenant: TenantContext,
        *,
        allow_404: bool = False,
        **kwargs,
    ) -> httpx.Response:
        """Send a request with the internal token and tenant header attached.

        Every failure becomes a `VectorStoreError` so callers have one exception
        type to map onto a 503. `allow_404` returns the response instead, for
        the lookups where "absent" is an answer rather than an error.
        """
        try:
            response = await self._client.request(
                method,
                f"{self._base_url}{path}",
                timeout=self._timeout,
                headers=self._headers(tenant),
                **kwargs,
            )
        except httpx.HTTPError as exc:
            raise VectorStoreError(f"vectorstore unreachable: {exc}") from exc
        if response.status_code == 404 and allow_404:
            return response
        if response.status_code >= 400:
            raise VectorStoreError(
                f"vectorstore returned {response.status_code}: {response.text[:500]}"
            )
        return response
