"""Persistence for source PDFs and rendered page images.

Closes the notebook's biggest gap: `converted_docs` was the only place page
images existed, so a kernel restart meant re-rendering and re-embedding
everything. Access goes through a Protocol so a later object-store adapter is a
drop-in.
"""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Protocol

from PIL import Image

from docrag.core.config import Settings
from docrag.core.ids import safe_segment


class Storage(Protocol):
    """What the services need of storage.

    Access goes through a Protocol so an object-store adapter is a drop-in: the
    only implementation today is `LocalStorage` over a mounted volume.
    """

    def put_pdf(self, user_id: str, doc_id: str, data: bytes) -> None:
        """Persist the source PDF for a tenant's document."""
        ...

    def get_pdf(self, user_id: str, doc_id: str) -> bytes:
        """Read back a source PDF. The worker uses this to render on retry."""
        ...

    def put_page(self, user_id: str, doc_id: str, page: int, image: Image.Image) -> str:
        """Persist a rendered page and return the path recorded in the payload."""
        ...

    def page_path(self, user_id: str, doc_id: str, page: int) -> Path | None:
        """Locate a rendered page, or None if it is not on disk."""
        ...

    def delete_pages(self, user_id: str, doc_id: str) -> None:
        """Remove every rendered page, keeping the source PDF. Idempotent."""
        ...

    def delete_document(self, user_id: str, doc_id: str) -> None:
        """Remove a document's PDF and every rendered page. Idempotent."""
        ...


class LocalStorage:
    """Filesystem-backed storage under a mounted volume.

    Layout:
        <root>/pdfs/<user_id>/<doc_id>.pdf
        <root>/pages/<user_id>/<doc_id>/0001.webp
    """

    def __init__(self, settings: Settings) -> None:
        """Bind to the storage root. Directories are created lazily, on write."""
        self._settings = settings
        self._pdf_dir = settings.pdf_dir
        self._page_dir = settings.page_dir

    # -- paths ---------------------------------------------------------------
    def _pdf_file(self, user_id: str, doc_id: str) -> Path:
        """Resolve a PDF path, validating both ids as path segments first.

        Validation lives here rather than only at the edge because this is the
        last point before a caller-supplied string becomes a filesystem path.
        """
        user = safe_segment(user_id, what="user_id")
        doc = safe_segment(doc_id, what="doc_id")
        return self._pdf_dir / user / f"{doc}.pdf"

    def _page_file(self, user_id: str, doc_id: str, page: int) -> Path:
        """Resolve a page path. Pages are 1-indexed and zero-padded, so they sort."""
        user = safe_segment(user_id, what="user_id")
        doc = safe_segment(doc_id, what="doc_id")
        if page < 1:
            raise ValueError(f"page must be >= 1, got {page}")
        suffix = self._settings.page_image_format.lower()
        return self._page_dir / user / doc / f"{page:04d}.{suffix}"

    def relative_page_path(self, user_id: str, doc_id: str, page: int) -> str:
        """Path as stored in the Qdrant payload: relative to the storage root."""
        return str(self._page_file(user_id, doc_id, page).relative_to(self._settings.storage_root))

    # -- writes --------------------------------------------------------------
    def put_pdf(self, user_id: str, doc_id: str, data: bytes) -> None:
        """Write the source PDF atomically."""
        target = self._pdf_file(user_id, doc_id)
        target.parent.mkdir(parents=True, exist_ok=True)
        # Write-then-rename: a crash mid-write must not leave a truncated PDF
        # that later reads would treat as valid.
        tmp = target.with_suffix(".pdf.tmp")
        tmp.write_bytes(data)
        tmp.replace(target)

    def put_page(self, user_id: str, doc_id: str, page: int, image: Image.Image) -> str:
        """Write a rendered page atomically and return its payload-relative path.

        Stored as WebP q85 for display. What goes to ColPali is the in-memory
        image, never this file, so the lossy encode cannot shift any vectors.
        """
        target = self._page_file(user_id, doc_id, page)
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_suffix(target.suffix + ".tmp")
        image.save(
            tmp,
            format=self._settings.page_image_format,
            quality=self._settings.page_image_quality,
        )
        tmp.replace(target)
        return self.relative_page_path(user_id, doc_id, page)

    # -- reads ---------------------------------------------------------------
    def get_pdf(self, user_id: str, doc_id: str) -> bytes:
        """Read a source PDF. Raises OSError if it is gone; the worker fails the job."""
        return self._pdf_file(user_id, doc_id).read_bytes()

    def page_path(self, user_id: str, doc_id: str, page: int) -> Path | None:
        """Locate a rendered page, or None if it is indexed but not on disk.

        Retrieval distinguishes the two: a missing file is a 410, not a 404.
        """
        path = self._page_file(user_id, doc_id, page)
        return path if path.is_file() else None

    # -- deletes -------------------------------------------------------------
    def delete_pages(self, user_id: str, doc_id: str) -> None:
        """Remove the rendered pages but keep the source PDF. Idempotent.

        This is the rollback used when an ingest attempt fails and another will
        follow: the retry has to re-render, so the PDF must survive.
        """
        shutil.rmtree(self._page_file(user_id, doc_id, 1).parent, ignore_errors=True)

    def delete_document(self, user_id: str, doc_id: str) -> None:
        """Remove the page directory and the PDF. Idempotent, so a retry is safe."""
        self.delete_pages(user_id, doc_id)
        self._pdf_file(user_id, doc_id).unlink(missing_ok=True)
