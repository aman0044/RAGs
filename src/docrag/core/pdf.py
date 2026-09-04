"""PDF -> page images. Used by the ingestion worker (and scripts/parity_check.py).

Lifted from `convert_dataset_to_images` in
Notebooks_docRAG/multimodal_docRAG_colpali_qdrant_insurance_data.ipynb, with the
dataset coupling removed. pdfplumber renders through pypdfium2, so there is no
poppler/pdf2image system dependency on this path.
"""

from __future__ import annotations

import io
from collections.abc import Iterator

import pdfplumber
from PIL import Image


class InvalidPDFError(ValueError):
    """Raised when bytes cannot be opened as a PDF.

    One type for the whole module because pdfminer raises a wide range of
    exception types, and every caller wants the same answer: reject the upload.
    """


def page_count(pdf_bytes: bytes) -> int:
    """Count pages, which doubles as the cheapest "is this really a PDF?" check.

    Callers use it to reject junk before it is written to the volume.
    """
    try:
        with pdfplumber.open(io.BytesIO(pdf_bytes)) as pdf:
            return len(pdf.pages)
    except Exception as exc:  # pdfminer raises a wide range of types
        raise InvalidPDFError(str(exc)) from exc


def iter_pages(pdf_bytes: bytes, dpi: int) -> Iterator[tuple[int, Image.Image]]:
    """Yield (1-indexed page number, RGB image).

    A generator so a 200-page PDF never materialises entirely in RAM -- the
    notebook held all 753 pages in a dict, which is exactly the behaviour a
    long-running worker must not inherit. Callers must consume it fully or close
    it; the PDF handle is released on exit.
    """
    try:
        pdf = pdfplumber.open(io.BytesIO(pdf_bytes))
    except Exception as exc:
        raise InvalidPDFError(str(exc)) from exc

    with pdf:
        for index, page in enumerate(pdf.pages, start=1):
            # `.original` is the PIL image behind pdfplumber's PageImage wrapper.
            yield index, page.to_image(resolution=dpi).original.convert("RGB")
