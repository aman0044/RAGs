# ColPali + Qdrant for Image-Native Document RAG

**Source notebook:** [`multimodal_docRAG_colpali_qdrant_insurance_data.ipynb`](multimodal_docRAG_colpali_qdrant_insurance_data.ipynb)
**Dataset used in this run:** `NikolaiSachok/strata-insurance-corpus` (753 single-page PDFs: claims,
identity docs, policies) — this is the project's primary target corpus (see
[CLAUDE.md](../CLAUDE.md)). The same pipeline was first prototyped on IKEA assembly-instruction
PDFs in [`multimodal_docRAG_colpali_qdrant.ipynb`](multimodal_docRAG_colpali_qdrant.ipynb); the
pipeline itself is domain-agnostic, and insurance documents are now the reference implementation.

---

## 1. Why this approach exists

Classic document RAG does OCR → layout detection → text chunking → text embedding. That pipeline
throws away anything that isn't running text: tables, forms, stamps, signatures, handwriting.
Insurance documents (policies, claims, identity forms — and, in this project's earlier prototype,
wordless IKEA line-art) are exactly that kind of document — dense, structured, and only partly
running text, where a value's *position* on the page carries as much meaning as the text itself.
**ColPali + Qdrant** replace the whole OCR/chunking stage with "embed the page image directly," and
give the vision-language model that answers the question the actual page image, not an OCR
transcript.

End-to-end shape:

```mermaid
flowchart LR
    A[PDF pages] -->|render| B[Page images]
    B -->|ColPali| C[Multi-vector embeddings]
    C -->|upsert| D[(Qdrant collection)]
    Q[Text query] -->|ColPali| E[Query multi-vector]
    E -->|MaxSim search| D
    D -->|top-k page images| F[Qwen3-VL]
    Q --> F
    F --> G[Grounded answer]
```

---

## 2. ColPali — what it is and how it works

Paper: [ColPali: Efficient Document Retrieval with Vision Language Models](https://arxiv.org/abs/2407.01449).
Model used in the notebook: `vidore/colpali-v1.3`, loaded via the `colpali_engine` library
(`ColPali`, `ColPaliProcessor`).

Key ideas:

- **No OCR, no layout parsing, no chunking.** Each page is treated as an image and fed straight
  into a fine-tuned vision-language model (PaliGemma backbone).
- **Multi-vector ("late interaction") representation.** Instead of pooling a page into one
  embedding, ColPali splits the page image into patches and produces **one embedding vector per
  patch** (in this notebook, a page came out as a `(1031, 128)` matrix — 1031 patches × 128-dim
  vectors). Text queries are embedded the same way, one vector per token.
- **Scoring — MaxSim (ColBERT-style late interaction).** Relevance isn't a single dot product.
  For every query-token vector, take its max cosine similarity against *all* patch vectors on a
  page, then sum those maxes across query tokens. This lets a single query term ("Sandra", "2023",
  a policy stamp) match whichever specific region of the page is actually relevant, instead of one
  pooled vector trying to represent the whole page.
- **Why it fits visually-dense/structured documents.** Because retrieval quality doesn't depend on
  OCR recall, it degrades gracefully on tables, forms, stamps, signatures, and handwriting — the
  content types that break conventional text-extraction RAG.

Notebook API surface (Section 4.1 / 4.2 / Section 5 of the notebook):

| Call | Purpose |
| --- | --- |
| `ColPali.from_pretrained(model_name, torch_dtype=torch.bfloat16, device_map=device)` | Load the vision-language retrieval model. |
| `ColPaliProcessor.from_pretrained(model_name)` | Load the matching processor (handles image/text preprocessing + special query-expansion tokens). |
| `processor.process_images(images=batch_images)` | Preprocess a batch of PIL page images for the model. |
| `model(**image_inputs)` | Produces the multi-vector embedding for each image (`[n_patches, 128]` per page). |
| `processor.process_queries(texts=[query_text])` | Preprocess a text query — pads with special expansion tokens so the query has enough "slots" for late interaction. |
| `model(**query_inputs)` | Produces the multi-vector embedding for the query (`[n_tokens, 128]`). |

Notes from the notebook worth knowing about:

- Loading `vidore/colpali-v1.3` prints a "LOAD REPORT" with `UNEXPECTED`/`MISSING` keys for
  `custom_text_proj.lora_*` — this is a known base-vs-LoRA key naming mismatch in some
  `colpali-engine` versions, not a sign of a broken checkpoint. The notebook has a commented-out
  manual key-remapping workaround (cell after model load) that isn't currently needed but is kept
  for reference if retrieval quality looks off.
- Embedding is batched (`batch_size = 4`) specifically to avoid GPU VRAM overflow — increase it only
  if you have headroom.

---

## 3. Qdrant — what it is and how it's used here

[Qdrant](https://qdrant.tech/) is the vector database. The feature this notebook actually depends
on is **native multi-vector storage with a `MAX_SIM` comparator** — it's one of the few vector DBs
that can run ColBERT/ColPali-style late-interaction scoring *inside* the database, so the app code
never has to loop over patch vectors itself.

Relevant features/config from the notebook (Section 3 and 4.2):

- **Client modes**: `QdrantClient(":memory:")` — no server needed, everything lives in the notebook
  process (used here for quick iteration). The commented-out alternative,
  `QdrantClient("http://localhost:5050")`, points at a real Qdrant server (Docker) for anything that
  needs to persist across process restarts or scale past what fits in RAM.
- **Collection schema for late interaction**:
  ```python
  client.create_collection(
      collection_name=collection_name,
      vectors_config={
          "colpali_vector": models.VectorParams(
              size=128,                          # ColPali per-patch embedding dim
              distance=models.Distance.COSINE,   # MaxSim runs on cosine similarity
              multivector_config=models.MultiVectorConfig(
                  comparator=models.MultiVectorComparator.MAX_SIM
              )
          )
      }
  )
  ```
  The named vector (`"colpali_vector"`) matters — it's referenced again at query time via
  `using="colpali_vector"`.
- **Upserting multi-vector points**: each page becomes one `PointStruct` whose `vector` field is
  the *entire* `[n_patches, 128]` matrix (not a single pooled vector), plus a `payload` carrying
  `doc_id`, `doc_name`, `label`, `page` — the metadata needed to map a hit back to an actual page
  image.
- **Querying**: `client.query_points(collection_name=..., query=query_vector_list,
  using="colpali_vector", limit=3)` — Qdrant runs MaxSim between the query's token vectors and every
  page's patch vectors, returns top-k pages ranked by summed max-similarity score.
- **Payload filtering** (commented out in the notebook, but wired up and ready to use): scope a
  search to one document via
  `query_filter=models.Filter(must=[models.FieldCondition(key="doc_name", match=models.MatchValue(value="policy.pdf"))])`.
  Useful once you know which document you're looking in and just want a specific page/section.

---

## 4. How ColPali + Qdrant combine into "Image RAG"

The retrieval half of the notebook (Sections 1–5) never touches OCR or extracted text — the
"documents" in the RAG sense are page images. Putting it together:

1. **Ingest**: render every PDF page to a PIL image (`pdf.pages[i].to_image(resolution=...).original`).
   No text extraction step at all.
2. **Index**: for each page image, get a ColPali multi-vector embedding and upsert it into Qdrant as
   one point, with lightweight payload metadata (doc id/name, label, page number) — enough to
   re-fetch the image later, since Qdrant stores vectors, not the images themselves.
3. **Query**: embed the user's text question with the same ColPali model/processor into a
   multi-vector query representation.
4. **Retrieve**: `query_points` against Qdrant runs MaxSim server-side and returns the top-k page
   hits ranked by score, each with payload pointing back to a specific page image.
5. **Re-hydrate images**: use the payload (`doc_id`, `page`) to pull the actual PIL image out of the
   in-memory `converted_docs` map (or, in a persistent setup, re-render/fetch from storage).
6. **Answer, grounded in the images**: pass the retrieved page image(s) *and* the original text
   query to a vision-language model (`Qwen/Qwen3-VL-8B-Instruct`) as a multi-image chat prompt. The
   VLM reads the diagrams/pages directly and answers — no intermediate text representation of the
   page ever exists in the pipeline.

This is the core trick of "Image RAG" here: retrieval and answering both operate on pixels, so
nothing that would be lost by OCR (a diagram, a table layout, a stamp, a hand-drawn arrow) is ever
thrown away.

---

## 5. How to use the notebook

### 5.1 Prerequisites

- A CUDA GPU. Both `vidore/colpali-v1.3` and `Qwen/Qwen3-VL-8B-Instruct` are loaded with
  `device_map="cuda"`/`"auto"`; the notebook will fall back to CPU only for ColPali
  (`device = "cuda" if torch.cuda.is_available() else "cpu"`), which will be very slow, and the
  Qwen3-VL load doesn't have the same fallback guard.
- **Dependencies are not yet declared in `pyproject.toml`** (it currently only lists `pdfplumber`).
  Before running, install into the `uv`-managed env:
  ```bash
  uv add colpali-engine qdrant-client transformers qwen-vl-utils datasets torch matplotlib accelerate
  ```
  (adjust `torch` for your CUDA version). This mirrors what the sibling
  [`multimodal_docRAG_colpali_qdrant.ipynb`](multimodal_docRAG_colpali_qdrant.ipynb) notebook needs —
  see the main [README.md](../README.md#setup) Setup section.
- First run downloads two large model checkpoints (ColPali + Qwen3-VL-8B) and the full 753-row
  `strata-insurance-corpus` dataset — expect a slow first pass and real disk/VRAM usage.

### 5.2 Run order (the notebook is meant to be run top to bottom, once)

1. **Section 1 — Download data**: pulls the HF dataset into `../data/...`; sanity-checks every PDF
   opens and has ≥1 page; prints the label distribution (claim/identity/policy).
2. **Section 2 — PDF → images**: `convert_dataset_to_images(train_ds)` renders every PDF page to a
   PIL image at 150 DPI, building `converted_docs = {doc_id: (list_of_images, doc_name)}`. This dict
   is the in-memory source of truth used later to re-hydrate images from a Qdrant hit — **it must
   stay in memory for search/answer cells to work**; don't restart the kernel between indexing and
   querying without re-running this cell.
3. **Section 3 — Initialise Qdrant**: creates the `colpali_insurance_documents` in-memory collection
   with the `MAX_SIM` multivector config described above.
4. **Section 4 — Register images**: loads ColPali (4.1), then embeds and upserts every page in
   small batches (4.2). This is the slow, GPU-bound step (753 pages here).
5. **Section 5 — Search**: edit `query_text`, re-run the embed-query + `query_points` cells, then
   call `show_all_search_results(search_results, converted_docs)` to visually inspect the top-k
   matched pages with their MaxSim scores.
6. **Section 6 — Answer with Qwen3-VL**: loads the VLM once (reusable across queries), then
   `answer_with_qwen3_rag(...)` takes the same `search_results` + `converted_docs` and produces a
   grounded natural-language answer from the retrieved page images.

### 5.3 What to change for your own query

- Just edit `query_text` in the Section 5/6 cells and re-run from that cell down — no need to
  re-index unless the underlying documents changed.
- To scope a search to one known document, uncomment the `query_filter=...` block in either the
  Section 5 search cell or the Section 6 pipeline cell, and set it to match on `doc_name` (or add
  your own payload field/filter).
- `limit=3` controls how many pages come back / get shown to the VLM — raise it if answers seem to
  be missing relevant context from a page that scored just outside top-3.

### 5.4 Gotchas encountered in this notebook

- **In-memory Qdrant (`:memory:`) does not persist.** Restarting the kernel means re-embedding and
  re-indexing all 753 pages from scratch. Switch to a Docker-hosted Qdrant
  (`QdrantClient("http://localhost:5050")`, already stubbed in as a comment) if you want the index
  to survive across sessions.
- **`converted_docs` is the only place original images live** — Qdrant only stores vectors +
  payload, not the images. If you ever need to persist retrieval results without keeping the whole
  notebook session alive, you'd need to save images to disk (or re-render from the PDFs using
  `doc_id`/`page` from the payload) rather than relying on the in-memory dict.
- **`batch_size = 4` in the indexing loop** is a VRAM safety valve, not a semantic choice — tune to
  your GPU.
- **The ColPali "LOAD REPORT" warning is expected**, not an error (see §2 notes above).
- **`min_pixels`/`max_pixels` on the Qwen3-VL processor** (`224*224` to `1024*1024`) cap how much
  the VLM rescales retrieved page images — if fine print/small hardware icons matter for your query,
  this range is the first thing to reconsider.

---

## 6. Where this fits in the broader project

Insurance documents are now this project's primary target corpus —
this notebook is the reference implementation. It runs the same ColPali + Qdrant pipeline first
prototyped in [`multimodal_docRAG_colpali_qdrant.ipynb`](multimodal_docRAG_colpali_qdrant.ipynb)
against IKEA assembly instructions, but over a larger, more varied document set (753 pages vs. 5
PDFs), which is what motivated the switch. Open architectural questions — Qdrant deployment for
persistence, how structured metadata (policy number, insured name, policy period, claim amount)
gets extracted and attached to retrieved pages, whether this graduates out of notebooks — are still
unresolved and tracked in CLAUDE.md, not in this notebook.
