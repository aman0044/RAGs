# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project status

This is a greenfield project — the directory is currently empty. This file is a forward-looking
plan, not a description of existing code. Update it as real structure, commands, and architecture
land; remove sections here as soon as they're superseded by something derivable from the code itself.

## Intent

An experimental, notebook-driven RAG (retrieval-augmented generation) system over multimodal
documents. "Multimodal" here means PDFs where text, tables, and images/figures are all treated as
retrievable content, not just plain text extraction.

Primary mode of work is exploration in Jupyter notebooks, not a packaged CLI or API service — the
goal is trying out RAG techniques for mixed-modality documents, not shipping a product.

## Dataset and use case

The dataset is IKEA furniture assembly instruction PDFs. The target experience: an assistant a
person can ask questions of while physically assembling furniture (e.g. "which screw goes here?",
"I'm stuck on step 5, what am I missing?").

This shapes the architecture in a non-obvious way: IKEA instructions are almost entirely wordless
line-art diagrams — numbered steps, exploded views, hardware call-outs, quantity icons, warning
symbols — with very little running text. So image/diagram understanding is the primary content,
not a secondary modality alongside body text like in a typical document. Expect indexing to be
organized around steps/panels (often one per page or per page region) rather than paragraphs, and
retrieval to need to resolve references like step numbers or part/hardware identifiers, not just
semantic text similarity.

## Planned tooling

Python project managed with `uv`.

```bash
uv sync                      # install dependencies
uv add <package>              # add a dependency
uv run jupyter lab             # launch notebooks for experimentation
uv run pytest                  # run tests (once a test suite exists)
uv run pytest tests/test_x.py::test_y   # run a single test
```

## Intended architecture (not yet implemented)

- **Ingestion**: parse IKEA PDFs page-by-page (or region-by-region) into discrete steps/panels —
  each carrying its diagram, any step number, hardware/part call-outs, and quantity icons — rather
  than flattening the PDF to a single text stream.
- **Embedding**: primarily image/diagram understanding (vision or vision-language embeddings) since
  most content is non-textual; sparse text (step numbers, part codes) likely needs separate
  structured extraction rather than plain-text embedding. Specific models not yet chosen.
- **Storage**: vector store choice not yet decided; will need to preserve step ordering and
  part/hardware metadata alongside embeddings, not just similarity search.
- **Retrieval**: needs to handle both semantic queries ("what does this symbol mean?") and direct
  reference lookups (step number, part number) — query/retrieval interface not yet decided; likely
  driven from notebooks initially rather than a service.

## Open decisions

These are unresolved and worth confirming with the user before assuming an answer:

- Vector store (e.g. local vs hosted).
- Embedding/model approach for diagrams (e.g. vision-language model captioning vs. image
  embeddings vs. OCR-assisted extraction of step numbers and part codes).
- How step/part metadata (step number, hardware IDs, quantities) is extracted and structured
  alongside the visual embedding — likely needed for exact-reference queries, not just semantic search.
- Whether/when this graduates from notebooks into a packaged CLI or API.
