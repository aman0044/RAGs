# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project status

Notebook-driven exploration is underway — this is no longer a greenfield/empty repo. Working
notebooks exist under `Notebooks_docRAG/` implementing an end-to-end ColPali + Qdrant + Qwen3-VL
image-RAG pipeline. See [README.md](README.md) for what's actually built; this file covers intent,
direction, and decisions still open. Keep this file in sync with the code — update or remove
sections as soon as they're superseded by something derivable from the notebooks themselves.

## Intent

An experimental, notebook-driven **Image RAG** (retrieval-augmented generation) system over
multimodal documents. "Multimodal" here means PDF pages are indexed and retrieved as **page
images** directly — not via OCR → layout detection → text-chunk → text-embedding. Text, tables,
stamps, and layout are all read by a vision-language model straight off the page image, rather than
extracted into a separate text representation first.

Primary mode of work is exploration in Jupyter notebooks, not a packaged CLI or API service — the
goal is trying out image-native RAG techniques, not shipping a product.

## Dataset and use case

**Primary/current dataset: insurance documents** — the
[`NikolaiSachok/strata-insurance-corpus`](https://huggingface.co/datasets/NikolaiSachok/strata-insurance-corpus)
HF dataset: 753 single-page PDFs across three types — policy (360), claim (313), identity (80). The
target experience: answer questions grounded in one specific document's actual page image — e.g.
"fetch the 2023-2024 policy for Sandra Doeey, what's the total insurance amount?" — without ever
producing an OCR/text transcript of the page.

This shapes the architecture in a non-obvious way: insurance documents mix free running text with
tables, forms, stamps, signatures, and dense structured layout (policy numbers, dates, named
insureds, amounts), where a value's *position* on the page carries as much meaning as the text
itself. So image understanding is the primary retrieval signal, not a secondary modality bolted
onto body text like in a typical text-RAG pipeline. Retrieval needs to resolve references like
policy-holder name, policy period, or claim/policy number — not just generic semantic text
similarity.

The project originally targeted IKEA furniture-assembly PDFs (near-wordless line-art diagrams —
numbered steps, exploded views, hardware call-outs), which first motivated the image-native
approach; that domain is still explored in
[`Notebooks_docRAG/multimodal_docRAG_byaldi.ipynb`](Notebooks_docRAG/multimodal_docRAG_byaldi.ipynb)
and
[`Notebooks_docRAG/multimodal_docRAG_colpali_qdrant.ipynb`](Notebooks_docRAG/multimodal_docRAG_colpali_qdrant.ipynb).
Insurance documents are now the primary focus and reference implementation — see
[`Notebooks_docRAG/multimodal_docRAG_colpali_qdrant_insurance_data.ipynb`](Notebooks_docRAG/multimodal_docRAG_colpali_qdrant_insurance_data.ipynb)
— because the larger, more varied corpus (753 vs. 5 documents) stress-tests retrieval at a scale
and diversity the IKEA set doesn't.

## Tooling and architecture (implemented)

Python project managed with `uv`.

```bash
uv sync                      # install dependencies
uv add <package>              # add a dependency
uv run jupyter lab             # launch notebooks for experimentation
uv run pytest                  # run tests (once a test suite exists)
uv run pytest tests/test_x.py::test_y   # run a single test
```

- **Ingestion**: PDF pages are rendered straight to images — pdfplumber's `page.to_image()` for the
  insurance corpus (decoded via the HF dataset's `Pdf` feature), `pdf2image` for the IKEA
  notebooks. No OCR or text-extraction step anywhere in the pipeline.
- **Embedding**: `vidore/colpali-v1.3` (ColPali, via `colpali_engine`) embeds each page image as a
  *multi-vector* — one embedding per image patch — instead of one pooled vector per page. Text
  queries are embedded the same way, one vector per token.
- **Storage/retrieval**: [Qdrant](https://qdrant.tech/), with a collection configured for a
  `MAX_SIM` multi-vector comparator — late-interaction (ColBERT-style) scoring runs server-side
  inside Qdrant instead of in application code.
- **Answering**: retrieved page images, plus the original text query, are passed as multi-image
  chat context to `Qwen/Qwen3-VL-8B-Instruct`, which answers grounded directly in the page images.

See
[`Notebooks_docRAG/KT_ColPali_Qdrant_ImageRAG.md`](Notebooks_docRAG/KT_ColPali_Qdrant_ImageRAG.md)
for a full walkthrough of ColPali, Qdrant, and this pipeline.

## Open decisions

These are unresolved and worth confirming with the user before assuming an answer:

- Qdrant deployment: notebooks currently use `:memory:` for iteration — local Docker vs. hosted
  Qdrant for anything that needs to persist across sessions isn't decided.
- How structured metadata (policy number, insured name, policy period, claim amount) gets extracted
  and attached to retrieved pages for exact-reference queries, rather than relying on the VLM to
  read it off the image every time.
- Whether/when this graduates from notebooks into a packaged CLI or API.
- Whether IKEA remains an active second domain or the project fully consolidates on insurance
  documents.
