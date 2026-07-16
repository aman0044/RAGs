# Multimodal Doc RAG — IKEA Assembly Assistant

An experimental, notebook-driven RAG (retrieval-augmented generation) system over IKEA furniture
assembly instruction PDFs. The goal is an assistant a person could query while physically
assembling furniture (e.g. "how many people are needed for this?", "how do I mount this to the
wall?").

IKEA instructions are almost entirely wordless line-art diagrams — numbered steps, exploded views,
hardware call-outs — with very little running text. So this project treats **page images as the
primary retrievable content** (via ColPali-style visual embeddings) rather than extracting and
embedding text, and uses a vision-language model to read the retrieved page images directly when
answering.

## Pipeline

Both notebooks implement the same end-to-end flow, with different tooling for the middle steps:

1. **Download** — fetch sample IKEA assembly-instruction PDFs.
2. **PDF → images** — render each PDF page to an image with `pdf2image`.
3. **Index** — embed each page image with a ColPali vision retrieval model.
4. **Retrieve** — embed a text query and find the best-matching page images.
5. **Answer** — feed the retrieved page images + the question to a vision-language model
   (Qwen3-VL-8B-Instruct), which answers grounded in what's on those pages.

## Notebooks

| Notebook | Indexing / retrieval | Notes |
| --- | --- | --- |
| [multimodal_docRAG_byaldi.ipynb](multimodal_docRAG_byaldi.ipynb) | [byaldi](https://github.com/AnswerDotAI/byaldi) (`RAGMultiModalModel`, `vidore/colpali-v1.2`) | Higher-level wrapper — indexes PDFs directly and persists the index to `.byaldi/`. Simplest path to a working retriever. |
| [multimodal_docRAG_colpali_qdrant.ipynb](multimodal_docRAG_colpali_qdrant.ipynb) | `colpali_engine` (`ColPali`, `ColPaliProcessor`) + [Qdrant](https://qdrant.tech/) | Lower-level: embeds pages manually and stores multi-vectors in a Qdrant collection configured for late-interaction (MaxSim) search — closer to how this would run against a real vector DB. |

Both notebooks end with the same answering step: page images retrieved for the query are passed
as multi-image context to `Qwen/Qwen3-VL-8B-Instruct`, which generates a grounded answer.

## Dataset

Five IKEA assembly manuals, downloaded to `data/` by the notebooks themselves:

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
- [`poppler`](https://poppler.freedesktop.org/) installed on the system (required by `pdf2image`)
- A CUDA GPU — both the ColPali retrieval model and Qwen3-VL-8B-Instruct are loaded onto `cuda`
  in the notebooks

```bash
uv sync                  # install project deps
uv run jupyter lab       # open the notebooks
```

`pyproject.toml` doesn't declare the model/ML dependencies yet — the working environment was set
up ad hoc. The notebooks import: `byaldi`, `colpali_engine`, `qdrant_client`, `transformers`,
`qwen_vl_utils`, `pdf2image`, `torch`, `matplotlib`, `accelerate`, and `requests`. Install these
into the `uv`-managed environment (e.g. `uv add <package>`), adjusting for your CUDA setup, before
running the notebooks.

## Project structure

```
data/                                    # downloaded IKEA PDFs
.byaldi/                                 # persisted byaldi index (image_index)
multimodal_docRAG_byaldi.ipynb           # approach 1: byaldi wrapper
multimodal_docRAG_colpali_qdrant.ipynb   # approach 2: raw ColPali + Qdrant
main.py                                  # scratch snippet, not a project entrypoint
```

## Status

Exploratory and notebook-driven — there's no packaged CLI or API yet. See
[CLAUDE.md](CLAUDE.md) for the broader intent, intended architecture, and open decisions (vector
store choice, step/part-metadata extraction, etc.).
