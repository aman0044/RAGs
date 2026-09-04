# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project status

Two surfaces now exist and serve different purposes:

- **`Notebooks_docRAG/`** — the exploration surface. End-to-end ColPali + Qdrant + Qwen3-VL
  image-RAG pipeline, still where new retrieval ideas get tried.
- **`src/docrag/`** — a packaged multi-tenant service (Docker + FastAPI) covering the *retrieval*
  half of the reference notebook, split into four deployables: `colpali/`, `vectorstore/`,
  `retrieval/`, `ingestion/` (plus `ingestion/worker/`), over a shared `core/`. VLM answering is
  deliberately not ported yet.

See [README.md](README.md) for what's built and [docs/SERVICE.md](docs/SERVICE.md) for the service
runbook; this file covers intent, direction, and decisions still open. Keep this file in sync with
the code — update or remove sections as soon as they're superseded by something derivable from the
code itself.

**Ingest is all-or-nothing.** If any page of a PDF fails to render, embed or index, every point
and page image that document wrote is deleted and the job reports `failed` with
`rolled_back: true` — a half-indexed document would return some pages and silently miss the rest.
Enforced by three checks in `ingestion/worker/tasks.py` (clean slate per attempt, per-upsert count,
final count verification), guarded by `tests/test_ingestion_worker.py`. `retrying` is a
non-terminal state: rolled back, but another attempt is coming. See
[docs/SERVICE.md](docs/SERVICE.md) for the state table.

When changing the service, four invariants are load-bearing and have tests guarding them
(`tests/test_tenant_isolation.py`):

1. `vectorstore/repo.py` is the only module that may hold a Qdrant client, because
   `_tenant_filter()` is what keeps one shared collection safe for many users. It lives in the
   only *service* allowed to import it — the others reach it over HTTP.
2. Importing `docrag.retrieval.main` or `docrag.ingestion.main` must not load `qdrant_client` or
   `torch`. If a change makes it do so, the split has degraded back into a shared library.
3. `TenantContext` is built in exactly four places, listed with their justification in
   `core/tenancy.py`. Two are public edges building one from an authenticated principal; two relay
   one over a channel closed to the outside (the internal token, the arq queue).
4. No pydantic model anywhere declares `user_id`/`tenant`/`tenant_id`. A tenant a caller can name
   in a request body is not a tenant.

Vectors cross every service boundary as `PackedArray` (base64 float16, ~264 KiB/page vs ~2–3 MiB as
JSON) and are decoded exactly once, in the vectorstore, next to the Qdrant call. Adding a decode in
retrieval or the worker would put megabytes of Python lists on the hot path for nothing.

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
uv pip install -e ".[api]"              # service deps into the existing venv
uv run --no-sync pytest -q              # 139 tests; no GPU or network needed
uv run --no-sync pytest tests/test_x.py::test_y   # run a single test
uv run jupyter lab                      # launch notebooks for experimentation
scripts/run_services.sh                 # start the stack (wraps docker compose)
scripts/test_health.sh --wait           # poll until every service reports ready
```

```bash
uv run python scripts/export_colpali_weights.py   # weights -> models/ (hardlinked, no extra disk)
```

> **Never run `uv sync` here.** The 5.3 GB venv was assembled with ad-hoc `uv pip install`s that
> `uv.lock` does not describe, and `uv sync` prunes everything outside the lock — it would delete
> torch, transformers and colpali_engine. Use `uv pip install`.

- **Ingestion**: PDF pages are rendered straight to images — pdfplumber's `page.to_image()` for the
  insurance corpus (decoded via the HF dataset's `Pdf` feature), `pdf2image` for the IKEA
  notebooks. No OCR or text-extraction step anywhere in the pipeline.
- **Embedding**: `vidore/colpali-v1.3` (ColPali, via `colpali_engine`) embeds each page image as a
  *multi-vector* — one embedding per image patch — instead of one pooled vector per page. Text
  queries are embedded the same way, one vector per token. Note that this checkpoint is a 109 MB
  **LoRA adapter**, not a full model: it needs `vidore/colpaligemma-3b-pt-448-base` (5.8 GB)
  underneath, which is why the model config is three settings — `colpali_model_name`
  (identity, reported by `/healthz`), `colpali_adapter` and `colpali_base_model` (the two leaf
  directories actually read off disk) — and why `scripts/export_colpali_weights.py` exists. See
  [docs/SERVICE.md §1.4](docs/SERVICE.md) — including the finding that loading the adapter by repo
  id silently drops its `custom_text_proj` LoRA, so scores from the two loaders are not comparable.
- **Storage/retrieval**: [Qdrant](https://qdrant.tech/), with a collection configured for a
  `MAX_SIM` multi-vector comparator — late-interaction (ColBERT-style) scoring runs server-side
  inside Qdrant instead of in application code.
- **Service** (`src/docrag`, retrieval only): seven containers — `qdrant` and `redis` as backing
  stores; `colpali` (GPU, the single ColPali instance) and `vectorstore` (the single Qdrant client)
  as internal services, reachable only on the compose network and only with
  `DOCRAG_INTERNAL_TOKEN`; `retrieval` (:8000, search + `/v1/pages` images, `/data` read-only) and
  `ingestion` (:8003, `/v1/documents` + `/v1/jobs`) as the public edges, plus `ingestion-worker`
  (arq, same image as ingestion). One shared collection with three named vectors: the full 1031×128 multivector (`hnsw_config(m=0)`,
  float16, on-disk) for reranking, plus two 39×128 mean-pooled vectors carrying the HNSW-indexed
  first stage. Ingest is async (202 + job id); search accepts a text or an image query.
- **Answering**: retrieved page images, plus the original text query, are passed as multi-image
  chat context to `Qwen/Qwen3-VL-8B-Instruct`, which answers grounded directly in the page images.
- **GPU budget**: colpali is capped at 16 GiB via `DOCRAG_GPU_MEMORY_LIMIT_GIB`
  (`torch.cuda.set_per_process_memory_fraction`; Docker cannot limit VRAM). Measured usage is
  ~8.7 GiB, so raise the cap before raising `DOCRAG_EMBED_BATCH_SIZE`.

See
[`Notebooks_docRAG/README.md`](Notebooks_docRAG/README.md)
for a full walkthrough of ColPali, Qdrant, and this pipeline.

## Open decisions

These are unresolved and worth confirming with the user before assuming an answer:

- How structured metadata (policy number, insured name, policy period, claim amount) gets extracted
  and attached to retrieved pages for exact-reference queries, rather than relying on the VLM to
  read it off the image every time. `data/strata-insurance-corpus/manifest.json` carries
  per-document `provenance` entries and is the obvious source.
- Whether the service grows a `/v1/ask` endpoint (Qwen3-VL over retrieved pages, ~16 GB in its own
  GPU container, calling retrieval for pages) or answering stays notebook-only.
- Whether a gateway goes in front of retrieval (:8000) and ingestion (:8003) so clients see one
  origin. They are currently two ports with disjoint path namespaces.
- **Whether re-ingesting an already-complete document should be a no-op.** `doc_id` is
  `sha256(pdf_bytes)`, so a re-upload reuses the same id — and because ingest is all-or-nothing, a
  re-ingest that fails rolls back the points from the *earlier, successful* run. A transient
  colpali outage during a redundant upload therefore leaves no document where a good one stood.
  The fix is small: the upload path already computes `duplicate=true`, so the job could verify
  `count(doc_id) == page_count` and succeed immediately without touching the GPU — faster, and the
  hazard disappears. The cost is that forcing a re-embed (after a model or pooling change) would
  then require an explicit delete first. Not decided; see
  [docs/SERVICE.md](docs/SERVICE.md) under "What all-or-nothing does and does not promise".
- Whether IKEA remains an active second domain or the project fully consolidates on insurance
  documents.
- Whether the reference notebook should adopt the explicit-path loader too. It currently calls
  `ColPali.from_pretrained("vidore/colpali-v1.3")`, which does not apply the `custom_text_proj`
  LoRA (docs/SERVICE.md §1.4) — so notebook and service now embed differently, and every committed
  score in the repo was measured on the unpatched path. Needs a GPU re-measure to resolve.

Resolved (2026-09-02), recorded so they don't get re-litigated:

- **Qdrant deployment** — local Docker with a named volume (`docker/compose.yaml`). Notebooks keep
  using `:memory:`.
- **Packaged API** — yes, FastAPI. Notebooks stay as the exploration surface.
- **Multi-tenancy** — one collection, `user_id` payload index with `is_tenant=True`. Explicitly
  *not* a container or collection per user; a new user needs no provisioning at all.
- **Deployment target** — local docker-compose only. Azure was scoped out, though the storage
  adapter and 12-factor config leave the door open.
