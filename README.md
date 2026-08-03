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
[Notebooks_docRAG/KT_ColPali_Qdrant_ImageRAG.md](Notebooks_docRAG/KT_ColPali_Qdrant_ImageRAG.md)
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
[Notebooks_docRAG/KT_ColPali_Qdrant_ImageRAG.md](Notebooks_docRAG/KT_ColPali_Qdrant_ImageRAG.md)
for a deep dive on how ColPali's multi-vector embeddings and Qdrant's `MAX_SIM` comparator work
together, plus a section-by-section walkthrough of the insurance notebook.

## Notebooks

All notebooks live under [`Notebooks_docRAG/`](Notebooks_docRAG/).

| Notebook | Indexing / retrieval | Notes |
| --- | --- | --- |
| [multimodal_docRAG_colpali_qdrant_insurance_data.ipynb](Notebooks_docRAG/multimodal_docRAG_colpali_qdrant_insurance_data.ipynb) | `colpali_engine` (`ColPali`, `ColPaliProcessor`, `vidore/colpali-v1.3`) + [Qdrant](https://qdrant.tech/) | **Reference implementation.** Embeds pages manually and stores multi-vectors in a Qdrant collection configured for late-interaction (MaxSim) search, over the 753-page `NikolaiSachok/strata-insurance-corpus` HF dataset. Fully documented in [KT_ColPali_Qdrant_ImageRAG.md](Notebooks_docRAG/KT_ColPali_Qdrant_ImageRAG.md). |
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
uv sync                  # install project deps
uv run jupyter lab       # open the notebooks
```

`pyproject.toml` doesn't declare the model/ML dependencies yet — the working environment was set
up ad hoc. Across the notebooks, the imports span: `byaldi`, `colpali_engine`, `qdrant_client`,
`transformers`, `qwen_vl_utils`, `datasets`, `pdf2image`, `pdfplumber`, `torch`, `matplotlib`,
`accelerate`, and `requests`. Install what a given notebook needs into the `uv`-managed environment
(e.g. `uv add <package>`), adjusting for your CUDA setup, before running it.

## Project structure

```
data/                                                        # downloaded PDFs (insurance corpus + IKEA)
.byaldi/                                                     # persisted byaldi index (image_index)
Notebooks_docRAG/
  multimodal_docRAG_colpali_qdrant_insurance_data.ipynb       # reference implementation: ColPali + Qdrant, insurance corpus
  multimodal_docRAG_colpali_qdrant.ipynb                     # earlier prototype: raw ColPali + Qdrant (IKEA)
  multimodal_docRAG_byaldi.ipynb                             # earliest prototype: byaldi wrapper (IKEA)
  KT_ColPali_Qdrant_ImageRAG.md                              # KT doc: ColPali + Qdrant + Image RAG walkthrough
download_dataset.py                                          # scratch script: download the insurance corpus standalone
main.py                                                      # scratch snippet, not a project entrypoint
```

## Status

Exploratory and notebook-driven — there's no packaged CLI or API yet. See
[CLAUDE.md](CLAUDE.md) for the broader intent, intended architecture, and open decisions (vector
store deployment, structured metadata extraction, etc.), and
[Notebooks_docRAG/KT_ColPali_Qdrant_ImageRAG.md](Notebooks_docRAG/KT_ColPali_Qdrant_ImageRAG.md)
for a deeper walkthrough of the ColPali + Qdrant + Qwen3-VL pipeline itself.
