# Multimodal Doc RAG — Insurance Document Image RAG

An experimental, notebook-driven **Image RAG** (retrieval-augmented generation) system over
insurance documents — policies, claims, and identity documents. The goal is answering questions
grounded in one specific document's actual page (e.g. "fetch the 2023-2024 policy for Sandra
Doeey, what's the total insurance amount?") without ever OCR'ing or text-extracting the page.

Insurance documents mix free running text with tables, forms, stamps, signatures, and dense
structured layout — where a value's *position* on the page carries as much meaning as the text
itself. So this project treats **page images as the primary retrievable content** (via
ColPali-style visual multi-vector embeddings) rather than extracting and chunking text, and uses a
vision-language model to read the retrieved page images directly when answering.

The reference implementation is
[`multimodal_docRAG_colpali_qdrant_insurance_data.ipynb`](Notebooks_docRAG/multimodal_docRAG_colpali_qdrant_insurance_data.ipynb).
See
[Notebooks_docRAG/README.md](Notebooks_docRAG/README.md)
for a full explainer of ColPali, Qdrant, and how to run that notebook.

This image-native approach was originally prototyped on IKEA furniture-assembly PDFs — still
present as
[multimodal_docRAG_byaldi.ipynb](Notebooks_docRAG/multimodal_docRAG_byaldi.ipynb) and
[multimodal_docRAG_colpali_qdrant.ipynb](Notebooks_docRAG/multimodal_docRAG_colpali_qdrant.ipynb) —
but insurance documents are now the primary focus.

## Pipeline

All notebooks implement the same end-to-end flow; they differ in indexing/retrieval tooling and,
for the insurance notebook, in how source PDFs are obtained and rendered:

1. **Download** — fetch source PDFs. The insurance notebook pulls the
   `NikolaiSachok/strata-insurance-corpus` dataset via the HuggingFace `datasets` library; the
   earlier IKEA notebooks download files directly.
2. **PDF → images** — render each PDF page to a PIL image. The insurance notebook renders pages via
   pdfplumber's `page.to_image()` (the dataset's `Pdf` feature decodes each record straight into a
   `pdfplumber.pdf.PDF`), so it doesn't need `pdf2image`/poppler at all; the IKEA notebooks use
   `pdf2image`.
3. **Index** — embed each page image with a ColPali vision retrieval model (`vidore/colpali-v1.3`
   or `v1.2`) as a *multi-vector* — one embedding per image patch, not one pooled vector per page.
4. **Retrieve** — embed a text query the same way, then run late-interaction (MaxSim) search — on
   the server side, inside Qdrant, for the Qdrant-based notebooks — to find the best-matching page
   images.
5. **Answer** — feed the retrieved page images + the question to a vision-language model
   (`Qwen/Qwen3-VL-8B-Instruct`), which answers grounded in what's actually on those pages, no OCR
   or text extraction involved anywhere in the pipeline.

See
[Notebooks_docRAG/README.md](Notebooks_docRAG/README.md)
for a deep dive on how ColPali's multi-vector embeddings and Qdrant's `MAX_SIM` comparator work
together, plus a section-by-section walkthrough of the insurance notebook.

## Notebooks

All notebooks live under [`Notebooks_docRAG/`](Notebooks_docRAG/).

| Notebook | Indexing / retrieval | Notes |
| --- | --- | --- |
| [multimodal_docRAG_colpali_qdrant_insurance_data.ipynb](Notebooks_docRAG/multimodal_docRAG_colpali_qdrant_insurance_data.ipynb) | `colpali_engine` (`ColPali`, `ColPaliProcessor`, `vidore/colpali-v1.3`) + [Qdrant](https://qdrant.tech/) | **Reference implementation.** Embeds pages manually and stores multi-vectors in a Qdrant collection configured for late-interaction (MaxSim) search, over the 753-page `NikolaiSachok/strata-insurance-corpus` HF dataset. Fully documented in [Notebooks_docRAG/README.md](Notebooks_docRAG/README.md). |
| [multimodal_docRAG_colpali_qdrant.ipynb](Notebooks_docRAG/multimodal_docRAG_colpali_qdrant.ipynb) | `colpali_engine` (`ColPali`, `ColPaliProcessor`) + Qdrant | Earlier prototype of the same approach, over the 5-PDF IKEA set. |
| [multimodal_docRAG_byaldi.ipynb](Notebooks_docRAG/multimodal_docRAG_byaldi.ipynb) | [byaldi](https://github.com/AnswerDotAI/byaldi) (`RAGMultiModalModel`, `vidore/colpali-v1.2`) | Earliest prototype — higher-level wrapper over the IKEA set, indexes PDFs directly and persists the index to `.byaldi/`. Simplest path to a working retriever. |

All three notebooks end with the same answering step: page images retrieved for the query are
passed as multi-image context to `Qwen/Qwen3-VL-8B-Instruct`, which generates a grounded answer.

## Dataset

**Primary — insurance forms** (used by the reference notebook):
[`NikolaiSachok/strata-insurance-corpus`](https://huggingface.co/datasets/NikolaiSachok/strata-insurance-corpus),
fetched via `datasets.load_dataset` and cached to `data/NikolaiSachok-strata-insurance-corpus`. 753
single-page PDFs across three labels:

| Label | Count |
| --- | --- |
| policy | 360 |
| claim | 313 |
| identity | 80 |

**Earlier prototype domain — IKEA assembly manuals** (used by the byaldi and colpali_qdrant
notebooks), downloaded to `data/` by the notebooks themselves:

| Product | Pages |
| --- | --- |
| BOAXEL (wall upright) | 20 |
| MALM (4-drawer chest) | 28 |
| BILLY (bookcase) | 16 |
| MICKE (desk) | 24 |
| ADILS (leg) | 8 |

## Setup

Prerequisites:

- Python 3.13, managed with [`uv`](https://docs.astral.sh/uv/)
- [`poppler`](https://poppler.freedesktop.org/) installed on the system (required by `pdf2image` —
  only needed for the byaldi and colpali_qdrant IKEA notebooks; the insurance notebook renders
  pages via pdfplumber instead)
- A CUDA GPU — the ColPali retrieval model and Qwen3-VL-8B-Instruct are loaded onto `cuda` in every
  notebook

```bash
uv pip install -e ".[api]"   # service deps
uv run jupyter lab           # open the notebooks
```

`pyproject.toml` declares real dependency groups — `api` (FastAPI, arq, redis; covers all four CPU
services), `gpu` (torch, transformers, colpali_engine; the colpali service only), `vlm`, `notebook`
— with `torch` pinned to the `cu130` index for this aarch64 / CUDA 13 host.

> **Do not run `uv sync` in the existing environment.** The 5.3 GB notebook venv was built with
> ad-hoc `uv pip install`s that `uv.lock` does not describe, and `uv sync` prunes anything not in
> the lock — it would remove torch, transformers and colpali_engine. Use `uv pip install` until the
> lockfile is regenerated deliberately.

## Service

The pipeline is also packaged as a multi-tenant HTTP service: four independently deployable
services over Qdrant and Redis, with per-user document upsert and search by text or image.

```
  public       retrieval :8000            ingestion :8003
               search, page images        upload, list, delete, jobs
                    │      │                   │      │
  internal          │  vectorstore :8002 ◄─────┘  ingestion-worker  ──┐
                    │  the only Qdrant client        (arq)            │
                    └──────► colpali :8001 ◄─────────────────────────-┘
                             the only ColPali instance
```

Each service owns one concern and is denied the others: colpali holds the model and cannot reach
Qdrant; the vectorstore holds the only Qdrant client and cannot load a model; retrieval serves the
read path with `/data` mounted read-only; ingestion owns the write path and embeds nothing inline.
Two of those boundaries are enforced by test — importing retrieval or ingestion must not even load
`qdrant_client` or `torch`.

```bash
cp .env.example .env    # set DOCRAG_API_KEY and DOCRAG_INTERNAL_TOKEN
scripts/run_services.sh            # start everything
scripts/test_health.sh --wait      # poll until ready (colpali loads ~6 GB first)
```

See **[docs/SERVICE.md](docs/SERVICE.md)** for the runbook: host prerequisites (disk, NVIDIA
container runtime), the API surface, the multi-tenancy model, the collection schema, and how to
verify a deployment against the corpus's golden question set.

The service is not a wrapper around the notebooks; it closes the gaps that made them
notebook-only — Qdrant persists instead of `:memory:`, page images are written to a volume instead
of living in a Python dict, point IDs are deterministic instead of a restarting counter, and every
query is filtered by tenant.

## Project structure

```
data/                                                        # downloaded PDFs (insurance corpus + IKEA)
.byaldi/                                                     # persisted byaldi index (image_index)
Notebooks_docRAG/
  multimodal_docRAG_colpali_qdrant_insurance_data.ipynb      # reference implementation: ColPali + Qdrant, insurance corpus
  multimodal_docRAG_colpali_qdrant.ipynb                     # earlier prototype: raw ColPali + Qdrant (IKEA)
  multimodal_docRAG_byaldi.ipynb                             # earliest prototype: byaldi wrapper (IKEA)
  README.md                                                  # ColPali + Qdrant + Image RAG walkthrough for the reference notebook
src/docrag/
  core/                                                      # shared only: config, wire types, tenancy, ids, codec, pdf, storage
  colpali/                                                   # SERVICE: the GPU-resident model, + its client
  vectorstore/                                               # SERVICE: the only Qdrant client, + its client
  retrieval/                                                 # SERVICE: search and page images (read path)
  ingestion/                                                 # SERVICE: document lifecycle, jobs, + worker/ (write path)
docker/                                                      # app.Dockerfile (4 CPU services), gpu.Dockerfile, compose.yaml
scripts/                                                     # backfill_corpus, eval_retrieval, parity_check
docs/SERVICE.md                                              # service runbook + architecture
tests/                                                       # 139 tests, no GPU or network needed
download_dataset.py                                          # scratch script: download the insurance corpus standalone
main.py                                                      # scratch snippet, not a project entrypoint
```

## Status

The notebooks remain the exploration surface; the service in `src/docrag` is the packaged form of
the reference notebook's pipeline (retrieval only — VLM answering is still notebook-only). See
[docs/SERVICE.md](docs/SERVICE.md) for the deployment runbook, [CLAUDE.md](CLAUDE.md) for intent
and open decisions, and
[Notebooks_docRAG/README.md](Notebooks_docRAG/README.md)
for a deeper walkthrough of the ColPali + Qdrant + Qwen3-VL pipeline itself.
