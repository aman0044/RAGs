"""HTTP client for the colpali service.

Imported by retrieval (query embedding) and by the ingestion worker (page
embedding). Deliberately the only way either reaches the model: nothing outside
`colpali/model.py` may import torch.
"""

from __future__ import annotations

import asyncio
import logging

import httpx
from PIL import Image

from docrag.colpali.schemas import (
    EmbedPagesResponse,
    EmbedTextResponse,
    PageEmbedding,
)
from docrag.core.config import Settings
from docrag.core.images import to_png_bytes
from docrag.core.wire import INTERNAL_TOKEN_HEADER


log = logging.getLogger(__name__)


class ColpaliError(RuntimeError):
    """Colpali was unreachable, or answered with an error status."""


class ColpaliClient:
    """Async client for the colpali service. One per process; it pools connections."""

    def __init__(self, settings: Settings, client: httpx.AsyncClient | None = None) -> None:
        """Bind to the configured colpali service.

        `client` is injectable so a caller can share one connection pool, or a
        test can substitute a transport; only a client we created is closed by
        `aclose`.
        """
        self._base_url = settings.colpali_url.rstrip("/")
        # Granular rather than one number: a dead or restarting peer shows up as
        # a connect failure in seconds, while the read timeout still allows a
        # real batch to queue behind another on colpali's single GPU lock.
        self._timeout = httpx.Timeout(
            settings.colpali_timeout_s,
            connect=settings.colpali_connect_timeout_s,
        )
        self._retries = max(0, settings.colpali_connect_retries)
        self._headers = {INTERNAL_TOKEN_HEADER: settings.internal_token or ""}
        self._client = client or httpx.AsyncClient(timeout=self._timeout)
        self._owns_client = client is None

    async def aclose(self) -> None:
        """Release the connection pool, unless the caller supplied it."""
        if self._owns_client:
            await self._client.aclose()

    async def healthy(self) -> bool:
        """Is the model loaded *and* still on the GPU?

        Never raises: this feeds a `/readyz` check, which must report a
        degraded dependency rather than fail with one.
        """
        try:
            response = await self._client.get(
                f"{self._base_url}/healthz", timeout=5, headers=self._headers
            )
        except httpx.HTTPError:
            return False
        if response.status_code != 200:
            return False
        # A model quietly offloaded to CPU keeps answering 200 while running at
        # roughly 1% of speed, so readiness has to assert residency, not liveness.
        return bool(response.json().get("resident_on_gpu"))

    async def embed_pages(self, images: list[Image.Image]) -> list[PageEmbedding]:
        """Document-side embedding: one full multivector and two pooled forms per image.

        Images go over the wire as PNG, not the stored WebP -- see
        `core.images.to_png_bytes` for why a lossy round-trip here would be
        invisible and wrong.
        """
        files = [
            ("files", (f"page_{index}.png", to_png_bytes(image), "image/png"))
            for index, image in enumerate(images)
        ]
        response = await self._post("/embed/pages", files=files)
        return EmbedPagesResponse.model_validate(response.json()).pages

    async def embed_queries(self, texts: list[str]) -> EmbedTextResponse:
        """Query-side embedding: one multivector per text, no pooled form."""
        response = await self._post("/embed/queries", json={"texts": texts})
        return EmbedTextResponse.model_validate(response.json())

    async def embed_query_image(self, data: bytes, filename: str = "query.png") -> PageEmbedding:
        """Embed raw image bytes used *as* a query.

        Takes bytes rather than a PIL image because the caller is relaying an
        upload it never needs to decode. The pooled forms come back too: a
        1031-vector query needs the cheap form to drive its prefetch stage.
        """
        response = await self._post(
            "/embed/query_image", files={"file": (filename, data, "application/octet-stream")}
        )
        return PageEmbedding.model_validate(response.json())

    async def _post(self, path: str, **kwargs) -> httpx.Response:
        """POST with the internal token attached, turning every failure into ColpaliError.

        One funnel for transport errors and error statuses alike, so callers
        have a single exception type to map onto a 503.

        Connection-level failures are retried with a short backoff, because the
        common cause is colpali being redeployed: without this, every in-flight
        job fails and then waits out a full arq retry cycle. A 5xx is *not*
        retried -- it means the request reached the model and something about it
        failed (an OOM, say), so repeating it just burns GPU time.
        """
        last: Exception | None = None
        for attempt in range(self._retries + 1):
            try:
                response = await self._client.post(
                    f"{self._base_url}{path}",
                    timeout=self._timeout,
                    headers=self._headers,
                    **kwargs,
                )
            except (httpx.ConnectError, httpx.ConnectTimeout, httpx.RemoteProtocolError) as exc:
                last = exc
                if attempt < self._retries:
                    delay = 0.5 * 2**attempt
                    log.warning(
                        "colpali connection failed (%s); retry %d/%d in %.1fs",
                        type(exc).__name__,
                        attempt + 1,
                        self._retries,
                        delay,
                    )
                    await asyncio.sleep(delay)
                    continue
                break
            except httpx.HTTPError as exc:
                # A read timeout or similar: the request did reach colpali, so
                # do not repeat what may already be running on the GPU.
                raise ColpaliError(f"colpali request failed: {exc}") from exc

            if response.status_code >= 400:
                raise ColpaliError(
                    f"colpali returned {response.status_code}: {response.text[:500]}"
                )
            return response

        raise ColpaliError(
            f"colpali unreachable after {self._retries + 1} attempt(s): {last}"
        ) from last
