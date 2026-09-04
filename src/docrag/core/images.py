"""Image decode/encode at the service boundaries."""

from __future__ import annotations

import io

from PIL import Image


def load_query_image(data: bytes) -> Image.Image:
    """Decode an uploaded image (a search query, or a page relayed to colpali)."""
    try:
        image = Image.open(io.BytesIO(data))
        image.load()
    except Exception as exc:
        raise ValueError(f"could not decode image: {exc}") from exc
    return image.convert("RGB")


def to_png_bytes(image: Image.Image) -> bytes:
    """Encode losslessly for the wire.

    Page images are *stored* as WebP q85 for display, but what goes to ColPali is
    PNG: a lossy round-trip before embedding would silently shift the vectors
    away from the notebook baseline the parity test checks against.
    """
    buffer = io.BytesIO()
    image.save(buffer, format="PNG", optimize=False)
    return buffer.getvalue()
