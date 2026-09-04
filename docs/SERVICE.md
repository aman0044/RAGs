# docrag service — runbook

Multi-tenant HTTP service around the pipeline in
[the insurance notebook](../Notebooks_docRAG/multimodal_docRAG_colpali_qdrant_insurance_data.ipynb):
per-user document upsert and search by text or image, split into four
independently deployable services.

---

## 0. Architecture

```
  public          retrieval :8000              ingestion :8003
                  search, page images          upload, list, delete, jobs
                       │        │                    │        │
                       │        └────────┬───────────┘        └── redis :6379
                       │                 │                            │
  internal             │          vectorstore :8002 ◄──── ingestion-worker
                       │          the only Qdrant client       (arq, same image
                       │                 │                      as ingestion)
                       └──────────► colpali :8001 ◄───────────────────┘
                                    the only ColPali instance
                                          │
  backing                            qdrant :6333
```

Each box is a container. What the split buys, service by service:

| Service | Module | Owns | Cannot |
| --- | --- | --- | --- |
| `colpali` | `src/docrag/colpali/` | the GPU-resident model | reach Qdrant or storage |
| `vectorstore` | `src/docrag/vectorstore/` | the only Qdrant client, the tenant filter | load a model |
| `retrieval` | `src/docrag/retrieval/` | search, page-image serving | write anything (`/data` is mounted `:ro`) |
| `ingestion` | `src/docrag/ingestion/` | document lifecycle, job records | search, or embed inline |
| `ingestion-worker` | `src/docrag/ingestion/worker/` | the render → embed → index pipeline | serve HTTP |

`src/docrag/core/` holds only what genuinely crosses all four: config, the
`PackedArray` wire type, `TenantContext`, id derivation, the codec, PDF
rendering, storage, and the header names.

Two properties are enforced by test rather than convention
(`tests/test_tenant_isolation.py`):

- Importing `docrag.retrieval.main` or `docrag.ingestion.main` must not load
  `qdrant_client` **or** `torch`. The boundary is process-level, not stylistic.
- No pydantic model anywhere declares a `user_id`, `tenant` or `tenant_id`
  field, so no handler can take its tenant from a request body.

**Why the extra hop is affordable.** Vectors cross every boundary as
`PackedArray` — base64 float16, ~264 KiB for a 1031×128 page against ~2–3 MiB as
JSON numbers. colpali packs once, retrieval and ingestion forward the bytes
untouched, and the vectorstore decodes once immediately before the Qdrant call.
The split also *removed* work: the synchronous Qdrant client's
`asyncio.to_thread` wrapping now lives only in the vectorstore, so neither API
process spends threads on it.

---

## 1. Host prerequisites

Three things must be true before anything builds. **These are the only steps that
touch the host; run them yourself.**

### 1.1 Free disk space

`/` is at 100% (22 G free) and `/var/lib/docker` shares it. The GPU image is
8–12 G. Docker is holding ~68 G that can be reclaimed:

```bash
docker builder prune -f            # ~19.5 G, always safe
docker image prune -f              # dangling only, safe
docker system df                   # check before going further
docker image prune -a -f           # ~47.8 G, but removes every image not backing
                                   # a running container — check `docker ps -a` first
```

### 1.2 Register the NVIDIA container runtime

`nvidia-container-toolkit 1.19.0` is installed but not wired into Docker
(`/etc/docker/daemon.json` does not exist, and `docker info` lists only `runc`):

```bash
sudo nvidia-ctk runtime configure --runtime=docker
sudo systemctl restart docker
docker info | grep -i runtimes      # expect: nvidia
```

> **The restart bounces every running container.** On this host that is Airflow
> (scheduler, webserver, postgres), `agentic-mongo`, and the stock_data
> postgres/redis. They have restart policies, but Airflow will interrupt any
> in-flight DAG run. Pick a quiet moment.

Verify GPU passthrough end to end:

```bash
docker run --rm --gpus all python:3.13-slim-bookworm bash -c \
  "pip install -q --index-url https://download.pytorch.org/whl/cu130 torch==2.11.0 && \
   python -c 'import torch; print(torch.cuda.is_available(), torch.cuda.get_device_capability())'"
# expect: True (12, 1)
```

`(12, 1)` is sm_121 — GB10 Grace Blackwell. `torch 2.11.0+cu130` publishes a
`cp313-manylinux_2_28_aarch64` wheel, which is why the GPU image needs no CUDA
base image: the `nvidia-*` pip wheels carry the userspace CUDA stack and the
container toolkit injects the driver.

### 1.3 Configure

```bash
cp .env.example .env
python -c "import secrets; print(secrets.token_urlsafe(32))"   # paste as DOCRAG_API_KEY
python -c "import secrets; print(secrets.token_urlsafe(32))"   # paste as DOCRAG_INTERNAL_TOKEN

# Materialise the weights the colpali container mounts (see 1.4).
uv run python scripts/export_colpali_weights.py
```

`DOCRAG_API_KEY` gates the two public services. `DOCRAG_INTERNAL_TOKEN` gates
colpali and vectorstore, which are also unpublished on the host — belt and
braces, because the vectorstore reads its tenant from a header and so must be
able to *check* that its caller is a docrag service rather than assume it from
network topology. Compose refuses to start if either is unset.

### 1.4 Model weights: two paths, not one

**`vidore/colpali-v1.3` is not a full model.** It is a 109 MB LoRA adapter whose
`adapter_config.json` names `vidore/colpaligemma-3b-pt-448-base` (5.8 GB) as its
base. Pointing the service at the adapter alone still resolves the base *by repo
id*, which is why "put the model on local disk" needs both halves named.

Three settings, separating identity from the two things read off disk:

| Setting | Means | Example |
| --- | --- | --- |
| `DOCRAG_COLPALI_MODEL_NAME` | what the model **is** — reported by `/healthz`, logged at startup, and the load source when no paths are set | `vidore/colpali-v1.3` |
| `DOCRAG_COLPALI_ADAPTER` | directory holding the LoRA, **and** the tokenizer/preprocessor (the base repo is weights only) | `/models/colpali-v1.3/adapter` |
| `DOCRAG_COLPALI_BASE_MODEL` | directory holding the base weights | `/models/colpali-v1.3/base` |

Both paths are the **leaf** directories, not their shared parent. Setting only
`DOCRAG_COLPALI_ADAPTER` is valid but half the job — the base still resolves by
repo id, and the service logs a warning saying so. `DOCRAG_COLPALI_MODEL` is
still accepted as an alias for `..._MODEL_NAME`, so an older `.env` keeps working.

```bash
uv run python scripts/export_colpali_weights.py
# -> models/colpali-v1.3/adapter   109 MB LoRA + tokenizer/preprocessor
# -> models/colpali-v1.3/base      5.85 GB of weights
```

The weight shards are **hardlinked** out of the host HF cache, so the export
adds no disk (verify with `stat -c %h` — a link count of 2 means the bytes are
shared). Configs and the tokenizer are *copied*, deliberately: a hardlinked
config shares an inode with the cache blob, so editing one in place silently
rewrites the HF cache for every other project on the machine.

`docker/compose.yaml` mounts `./models` at `/models:ro` and sets:

```yaml
DOCRAG_COLPALI_MODEL_NAME: vidore/colpali-v1.3
DOCRAG_COLPALI_ADAPTER: /models/colpali-v1.3/adapter
DOCRAG_COLPALI_BASE_MODEL: /models/colpali-v1.3/base
HF_HUB_OFFLINE: "1"        # belt and braces
TRANSFORMERS_OFFLINE: "1"
```

With both paths set, `colpali/model.py` loads the base from disk and merges the
adapter into it via peft. Nothing consults the hub, the HF cache, or
`base_model_name_or_path`. Leave `DOCRAG_COLPALI_BASE_MODEL` unset to go back to
resolving through the cache (mount it at `/hf` with `HF_HOME=/hf`).

> ### The two loaders are not numerically identical
>
> Loading the adapter alone — `ColPali.from_pretrained("vidore/colpali-v1.3")`,
> which is what this service did before local paths existed, and what the
> reference notebook still does — **silently fails to apply the adapter's
> `custom_text_proj` LoRA**, the final 128-dim projection. The checkpoint holds
> `base_model.model.custom_text_proj.lora_{A,B}.weight`; the live PeftModel
> expects `custom_text_proj.lora_{A,B}.default.weight`. The keys do not match,
> so transformers reports them `UNEXPECTED`/`MISSING` and initialises fresh
> ones — with `lora_B` at zero, making the delta vanish. Measured on this host
> (transformers 5.13.1, peft 0.19.1, colpali-engine 0.3.17):
>
> | | `lora_A` norm | `lora_B` norm |
> | --- | --- | --- |
> | adapter checkpoint | 8.7124 | 0.6812 |
> | loaded by repo id | 7.9884 (random) | **0.0000** |
> | base + merged adapter | 8.7124 | 0.6812 |
>
> Merging moves `custom_text_proj.weight` by 1.11 against a norm of 10.15 — a
> ~11% change to the output projection. Embeddings differ between the two
> loaders by 0.961 min row cosine (0.991 mean), far outside
> `parity_check.py`'s 0.999 threshold.
>
> The explicit-path loader is the correct one. But it means **retrieval scores
> from before this change are not comparable**, including the anchor in section
> 6 — re-measure before trusting it. `parity_check.py` takes `--base-model` so
> both sides load the same way; pass it whenever the service has it set, or the
> check compares two different models and blames the container.

---

## 2. Run

```bash
scripts/run_services.sh                    # build + start; checks .env, weights, nvidia runtime
scripts/test_health.sh --wait              # poll until ready
scripts/run_services.sh logs colpali       # first boot loads ~6 GB of weights
```

Both wrap `docker compose` with **`--env-file .env`**, which is not optional:
given only `-f docker/compose.yaml`, compose takes its *project directory* from
the compose file's location, looks for `docker/.env`, and every `${VAR:?}` in
the file fails even though the repo-root `.env` is correct. `--project-directory .`
fixes the lookup but re-anchors the `../models` and `../storage` volume paths one
level above the repo, so don't use it.

The raw equivalents:

```bash
docker compose --env-file .env -f docker/compose.yaml up -d --build
curl -s localhost:8000/readyz | jq                        # retrieval
curl -s localhost:8003/readyz | jq                        # ingestion
```

Retrieval's `readyz` returns 503 until the vectorstore is reachable **and**
colpali reports `resident_on_gpu`. Ingestion's deliberately does *not* check
colpali: only the worker needs the model, and an upload is still worth accepting
while the GPU restarts — the job waits in the queue and drains when it returns.

Model weights are mounted from `~/.cache/huggingface` (already ~48 G cached) with
`HF_HUB_OFFLINE=1`, so no container ever downloads 16 G of weights on its own.

| Container | Image | Host port | Notes |
| --- | --- | --- | --- |
| `qdrant` | `qdrant/qdrant:v1.19.0` | — | ≥1.11 required for `is_tenant`; reached only by `vectorstore` |
| `redis` | `redis:7-alpine` | — | job queue + job status |
| `colpali` | `docker/gpu.Dockerfile` | 127.0.0.1:8001 | the only GPU container; loads weights from `/models`, never the HF cache |
| `vectorstore` | `docker/app.Dockerfile` | — | the only Qdrant client; unpublished by design |
| `retrieval` | `docker/app.Dockerfile` | 8000 | public read path; `/data` mounted read-only |
| `ingestion` | `docker/app.Dockerfile` | 8003 | public write path |
| `ingestion-worker` | `docker/app.Dockerfile` | — | `arq`; renders PDFs, calls colpali and vectorstore |

Restarting one service no longer restarts the rest: `docker compose -f
docker/compose.yaml restart retrieval` leaves the model resident on the GPU.

---

## 3. API

Two public hosts, disjoint path namespaces — nothing routes by verb:

| Path | Service | Port |
| --- | --- | --- |
| `POST /v1/search/text`, `POST /v1/search/image` | retrieval | 8000 |
| `GET /v1/pages/{doc_id}/{page}/image` | retrieval | 8000 |
| `POST /v1/documents`, `GET /v1/documents`, `DELETE /v1/documents/{doc_id}` | ingestion | 8003 |
| `GET /v1/jobs/{job_id}` | ingestion | 8003 |

Every request needs `X-API-Key` and `X-User-Id`.

```bash
export K=$(grep DOCRAG_API_KEY .env | cut -d= -f2)
export H="-H 'X-API-Key: $K' -H 'X-User-Id: alice'"
```

### Ingest is all-or-nothing

If any page of a PDF fails to render, embed or index, **everything that
document wrote is deleted** — its points in Qdrant and its rendered page images
— and the job reports `failed` with `rolled_back: true`. A half-indexed
document is worse than an absent one: search would return some of its pages and
silently miss the rest, and nothing in a hit says the document is incomplete.

Three things enforce it, because trusting the writes is not enough:

1. **Every attempt starts from zero.** The task deletes whatever is already
   indexed for that `doc_id` before rendering. An attempt killed by SIGKILL
   runs no rollback, and derived point ids would otherwise only overwrite the
   pages the *next* attempt reaches — leaving any extras from before.
2. **Every upsert is checked** against the number of pages sent. A short write
   is a `PartialIndexError`, not a silent gap.
3. **The final count is verified.** Before the job is called successful,
   `count(doc_id)` must equal the PDF's page count.

If the pre-flight delete fails, the attempt aborts before rendering anything —
without a clean slate there is no way to guarantee the end state.

Job states, and what a client should do with them:

| `state` | Terminal | Meaning |
| --- | --- | --- |
| `queued` | no | accepted, not yet picked up |
| `running` | no | in progress; `pages_done` advances per batch |
| `retrying` | **no** | the attempt failed and was rolled back, but another is scheduled (`attempt`/`max_attempts`). Reporting this as `failed` would tell a client the document is gone while the service is still working on it |
| `succeeded` | yes | every page indexed and verified |
| `failed` | yes | gave up. With `rolled_back: true`, nothing of the document remains |

An unreadable PDF is rejected at upload with `422` and never reaches the worker.
If one becomes unreadable *after* upload, the worker fails it without consuming
retries — re-rendering something that will never parse only burns GPU.

`DOCRAG_WORKER_MAX_TRIES` (3) bounds the attempts. Each one re-renders and
re-embeds from scratch, since the previous attempt left nothing, which is why it
is deliberately low.

#### What "all-or-nothing" does and does not promise

- **Eventual, not transactional.** Pages are upserted batch by batch, so during
  an ingest that has not failed *yet*, a document is partially searchable. Qdrant
  has no transactions; the guarantee is that a failure removes everything, not
  that nothing is visible until the end. A client that must never see a partial
  document should wait for `succeeded` before searching — the `202` response's
  `job_id` exists for exactly that.
- **A failed rollback is the one hole.** `_roll_back` runs from an exception
  handler and deliberately never raises: whatever went wrong there must not
  replace the error the client needs to see. If the vectorstore is also
  unreachable for deletes, the document can stay partially indexed, and the
  worker logs `ROLLBACK INCOMPLETE` at error level. That string is worth an
  alert — it is the only path to a partial document surviving.
- **Rolling back can destroy a previously-good copy.** `doc_id` is
  `sha256(pdf_bytes)`, so re-uploading a document that is already fully indexed
  reuses the same id. If that re-ingest then fails, the rollback deletes the
  points from the *earlier, successful* run: a transient colpali outage during a
  redundant upload leaves you with no document instead of the one you had. This
  follows the rule as written — everything belonging to that PDF is deleted —
  but it is worth knowing before scripting bulk re-uploads. See the open
  decision in [CLAUDE.md](../CLAUDE.md).

#### Implementation constraint: retries must raise `arq.worker.Retry`

`ingest_document` raises `Retry(defer=...)` for a retryable failure rather than
re-raising the original exception, and that is not stylistic. **arq only re-runs
a job for `Retry`, `RetryJob` or cancellation** — a plain exception lands in its
terminal branch (`finish = True` in `Worker.run_job`) and the job is never
attempted again. Re-raising the cause would leave the record at `retrying` with
no retry ever coming, which is indistinguishable from a hang.

So: the original error goes into the job record (that is what the client reads),
and `Retry` goes to arq. Only the final attempt re-raises the original, because
by then no further attempt should be scheduled.
`tests/test_ingestion_worker.py` asserts the exception *type* on both paths —
`pytest.raises(RuntimeError)` alone will not catch a regression here, since
`Retry` subclasses `RuntimeError`.

### Ingest (async)

```bash
curl -sX POST localhost:8003/v1/documents \
  -H "X-API-Key: $K" -H "X-User-Id: alice" \
  -F "file=@policy.pdf" -F "label=policy"
# {"job_id":"alice:9f2c...","doc_id":"3b1e...","doc_name":"policy.pdf",
#  "state":"queued","duplicate":false}

curl -s localhost:8003/v1/jobs/alice:9f2c... -H "X-API-Key: $K" -H "X-User-Id: alice"
# {"state":"succeeded","pages_total":1,"pages_done":1,"rolled_back":false,
#  "attempt":1,"max_attempts":3,"stalled":false,...}

# A document that could not be fully indexed:
# {"state":"failed","rolled_back":true,"pages_done":0,"attempt":3,
#  "max_attempts":3,"error":"ColpaliError: colpali returned 500: ..."}
```

### Search

```bash
# text query
curl -sX POST localhost:8000/v1/search/text \
  -H "X-API-Key: $K" -H "X-User-Id: alice" -H 'Content-Type: application/json' \
  -d '{"query":"fetch policy of Sandra Doeey from year 2023-2024","top_k":3}'

# image query
curl -sX POST localhost:8000/v1/search/image \
  -H "X-API-Key: $K" -H "X-User-Id: alice" \
  -F "file=@crop.png" -F "top_k=3"
```

Both return `hits[]` with `doc_id`, `doc_name`, `page`, `label`, `score` and an
`image_url`.

> **Scores are not comparable across modalities.** MaxSim sums over query
> vectors: a text query is ~20 vectors (tokens plus ColPali's 10 augmentation pad
> tokens), an image query is 1031. Text scores land around 15–18; image scores
> are two orders of magnitude larger. Never apply one threshold to both.

`image_url` on each hit is a path on **retrieval** (`/v1/pages/{doc_id}/{page}/image`),
so a hit and its image always come from the same host.

Other routes: `GET /v1/documents` and `DELETE /v1/documents/{doc_id}` on
ingestion. Full schemas at `localhost:8000/docs` and `localhost:8003/docs`; the
internal services' schemas are at `/docs` on their own ports if you publish
them.

---

## 4. Multi-tenancy

One Qdrant collection (`docrag_pages`) holds every tenant's pages. Isolation
comes from a `user_id` keyword payload index created with `is_tenant=True`, which
makes Qdrant physically group each tenant's points into their own storage
segments — so a filtered search reads only that tenant's data. Qdrant's own FAQ
discourages a collection per user, and a container per user is a strictly worse
version of the same idea: a process, port, volume and baseline RSS per tenant,
with onboarding becoming an orchestration event that can fail.

Onboarding a new user is therefore a **no-op**: the first upload creates the
tenant. Removing one is `QdrantRepo.delete_tenant`.

The invariants that make this safe:

- `vectorstore/repo.py` is the only module that holds a Qdrant client — and it
  lives in the only service permitted to import it. Retrieval and ingestion have
  no client to build an unfiltered query with, and Qdrant is not published to
  them.
- `_tenant_filter()` is the only place a filter is built, and the `user_id` term
  has no bypass.
- A `TenantContext` is constructed in exactly four places, each documented in
  `core/tenancy.py`: the two public edges (`retrieval/deps.py`,
  `ingestion/deps.py`) build one from the authenticated principal;
  `vectorstore/deps.py` and `ingestion/worker/tasks.py` each *relay* one that a
  trusted caller already authenticated — over the internal-token channel and the
  private arq queue respectively.
- No pydantic model declares a tenant field, so a tenant can never arrive in a
  request body.
- `tests/test_tenant_isolation.py` fails the build if a Qdrant client appears
  outside the repository, if `qdrant_client` or `torch` gets imported by a
  public service, if a fifth `TenantContext` construction site appears, or if a
  schema grows a tenant field.

Today the principal is `X-User-Id` behind a shared `X-API-Key`. Swapping that for
an OIDC/JWT `sub` claim is a change to the two `deps.py` modules at the public
edge — the vectorstore never sees a credential, only a validated tenant id.

---

## 5. Collection schema

Three named vectors per page, fixed at create time (named vectors cannot be
added later without re-embedding):

| Vector | Shape | Config | Role |
| --- | --- | --- | --- |
| `colpali_full` | 1031×128 | `hnsw_config(m=0)`, `float16`, `on_disk` | rerank only |
| `pooled_rows` | 39×128 | HNSW, `float16` | first-stage retrieval |
| `pooled_cols` | 39×128 | HNSW, `float16` | first-stage retrieval |

Pooling collapses the fixed 32×32 patch grid along each axis and re-normalises,
appending the 7 prompt-token vectors — Qdrant's documented "PDF retrieval at
scale" pattern. Cost per page: 264 KiB on disk, 19.5 KiB in RAM (vs 515 KiB in
the notebook's float32 layout).

| Corpus | full (disk) | pooled (RAM) |
| --- | --- | --- |
| 753 pages | 194 MiB | 14 MiB |
| 10k pages | 2.6 GiB | 190 MiB |
| 100k pages | 26 GiB | 1.9 GiB |

IDs are deterministic: `doc_id = sha256(pdf_bytes)[:32]`,
`point_id = uuid5(ns, "user|doc|page")`. Re-uploading the same file overwrites in
place instead of duplicating — the notebook's global `point_id_counter` restarted
at 0 every run and silently clobbered unrelated documents.

---

## 6. Verification

```bash
uv run --no-sync pytest -q            # 139 tests, no GPU or network needed
```

Against a running stack:

```bash
# 1. embedding parity: the colpali service vs ColPali loaded locally.
#    --base-model MUST match the service's DOCRAG_COLPALI_BASE_MODEL (see 1.4),
#    or the two sides load different models and the check fails on that alone.
export DOCRAG_INTERNAL_TOKEN=$(grep DOCRAG_INTERNAL_TOKEN .env | cut -d= -f2)
uv run python scripts/parity_check.py \
  --pdf data/strata-insurance-corpus/docs/policy/<file>.pdf \
  --adapter ./models/colpali-v1.3/adapter \
  --base-model ./models/colpali-v1.3/base
# expects shape (1031, 128) and min row cosine > 0.999 on all three vectors

# 2. backfill the corpus as user `demo`
uv run python scripts/backfill_corpus.py --user demo --limit 20    # smoke first
uv run python scripts/backfill_corpus.py --user demo               # all 753

# 3. retrieval regression against the corpus's own golden set
uv run python scripts/eval_retrieval.py --user demo --k 3 --out baseline.jsonl

# 4. prefetch fidelity: recall must not drop when the pooled tier is enabled
DOCRAG_ENABLE_PREFETCH=false docker compose --env-file .env -f docker/compose.yaml up -d vectorstore
uv run python scripts/eval_retrieval.py --user demo --k 3 --out single_stage.jsonl
# compare hit@k between the two; if it drops, raise DOCRAG_PREFETCH_K before
# abandoning the pooled tier

# 5. restart durability — the thing `:memory:` could not do
docker compose --env-file .env -f docker/compose.yaml down && docker compose --env-file .env -f docker/compose.yaml up -d
uv run python scripts/eval_retrieval.py --user demo --k 3   # same numbers, no re-embedding
```

`golden.jsonl` ships 671 questions; 480 of them have relevant documents among the
753 PDFs, split 548 semantic / 120 multi-hop / 3 aggregation.

Known-good notebook anchor: `"fetch policy of Sandra Doeey from year 2023-2024"`
returned corpus rows 560, 701, 713 at scores 15.32 / 14.92 / 14.91.

> **Stale.** Measured on the repo-id loader, which does not apply the
> `custom_text_proj` LoRA (see 1.4). Re-measure against the explicit-path
> loader before using these as a regression baseline.

---

## 7. Operational notes

- **Silent CPU offload is the failure mode to watch.** The committed notebook
  contains `WARNING:accelerate.big_modeling: Some parameters are on the meta
  device because they were offloaded to the cpu and disk.` colpali refuses
  to start if its parameters are not on CUDA (override with
  `DOCRAG_ALLOW_CPU_FALLBACK=true`), and retrieval's `/readyz` asserts residency
  rather than liveness.
- **GPU concurrency is serialised** by an `asyncio.Lock` inside colpali; the
  worker runs `max_jobs=2`. Extra worker concurrency just queues on that lock
  while holding PDFs in memory.
- **GPU memory is capped at 16 GiB** (`DOCRAG_GPU_MEMORY_LIMIT_GIB`), enforced
  in-process via `torch.cuda.set_per_process_memory_fraction`. Docker has no
  cgroup for VRAM — `deploy.resources.limits` cannot express it — so this is the
  only place the ceiling can live. Measured footprint is ~8.7 GiB (5.9 GB of
  weights plus the CUDA context and activations at `embed_batch_size=4`), so the
  cap leaves headroom at the batch size below. `GET :8001/healthz` reports the
  limit and current reserved bytes (`scripts/test_health.sh` prints it as
  `gpu_gib: reserved/limit`), so headroom is checkable without shelling in.
  The cap bounds PyTorch's caching allocator; the CUDA context (~150–500 MiB)
  and cuBLAS workspaces sit outside it, so true device usage is modestly higher.
  Set to empty/None for no cap.
- **Scale the services independently.** `docker compose up -d --scale
  retrieval=3` adds read capacity without touching the GPU or the write path;
  `--scale ingestion-worker=2` only helps if colpali is not already the
  bottleneck, which it usually is.
- **`uv sync` will destroy the notebook venv.** The 5.3 G environment was built
  with ad-hoc `uv pip install`s that the lockfile does not describe; `uv sync`
  prunes anything not in the lock. Use `uv pip install` for this project until
  the lockfile is regenerated deliberately.
- **`DOCRAG_EMBED_BATCH_SIZE` must be set on `colpali`, not just the worker.**
  `colpali/model.py` chunks by it, so colpali's value is what decides peak VRAM;
  the worker's only decides how often it flushes. It was set only on the worker,
  which left the GPU batch at the default 4 while looking configured.
- **Batch size is bounded by discarded logits, not by the activations.** Peak
  cost is dominated by PaliGemma's LM head materialising
  `batch x 1031 x 257216` fp32 logits — **0.99 GiB per page** — which
  `ColPali.forward` then throws away in favour of `hidden_states[-1]`. Measured
  on the GB10 under the 16 GiB cap:

  | `embed_batch_size` | logits | peak reserved | outcome |
  | --- | --- | --- | --- |
  | 2 | 1.98 GiB | 10.74 GiB | ok, 33% headroom |
  | 4 | 3.95 GiB | ~15.7 GiB | **CUDA OOM** |

  So 2 is the default. Going higher means raising the cap — or eliminating the
  waste, which needs `colpali_engine` to call the base transformer rather than
  the full `PaliGemmaForConditionalGeneration`. That is an upstream change and
  is not attempted here; it would roughly double the batch that fits.
- **Job liveness is defended in four places.** A job stopped progressing in
  practice for two reasons — its worker was killed, or it was blocked inside a
  colpali call — and each is addressed where it can actually be detected:

  | Mechanism | What it stops |
  | --- | --- |
  | `GET /v1/jobs/{id}` returns `stalled` + `stale_for_s` when a `running` record has not been touched for `DOCRAG_JOB_STALE_AFTER_S` (120s) | a client waiting forever on a job nobody is working on. `state` is unchanged, so existing clients keep working |
  | The worker clears every `arq:in-progress:*` lock at startup | leftover locks blocking re-execution for `job_timeout + 10`. A restart is now a full recovery |
  | `stop_grace_period: 60s` on the worker | SIGKILL before arq's cancel-and-release cleanup finishes — the thing that created those locks |
  | colpali client: 5s connect timeout, 60s read (was 300s), 3 retries on connection errors only | a redeploy failing in-flight jobs, and a hang holding a worker slot for 5 minutes. A 5xx is never retried — it reached the GPU |

  The worker touches the record at every batch flush (~0.6s at
  `embed_batch_size=2`), so a healthy job never trips the staleness threshold.
  `scripts/test_health.sh` prints queue depth and lock count; a lock count that
  stays above zero while the queue does not shrink is the signature to look for.

- **If it still happens: a job stuck in `running` means a stale arq lock, not slow work.**
  arq derives `in_progress_timeout_s = job_timeout + 10` and sets an
  `arq:in-progress:<job_id>` key when it picks a job up. A worker killed
  mid-job leaves that key behind, and arq then refuses to re-run the job until
  it expires — while the job record stays at `running`, so a polling client sees
  no progress and no failure. Diagnose and recover:

  ```bash
  docker exec docrag-redis-1 redis-cli --raw ZCARD arq:queue          # queued
  docker exec docrag-redis-1 redis-cli --raw KEYS 'arq:in-progress:*' # locks
  # Clearing them is safe: re-ingest is idempotent (derived point ids).
  docker exec docrag-redis-1 sh -c \
    'for k in $(redis-cli --raw KEYS "arq:in-progress:*"); do redis-cli DEL "$k"; done'
  ```

  Restarting the worker now does the same thing automatically (it sweeps the
  locks on startup), so prefer that:

  ```bash
  docker compose --env-file .env -f docker/compose.yaml restart ingestion-worker
  ```

  `job_timeout` is also 900 rather than 3600, capping the worst case at ~15
  minutes instead of an hour, and `ingestion-worker` no longer declares
  `depends_on: colpali` — that made `docker compose up -d colpali` restart the
  worker and abandon whatever it was running. The notebook's §3.1 reads the
  `stalled` flag and stops instead of spinning.
- **Page images on the wire are PNG, on disk are WebP q85.** A lossy round-trip
  before embedding would shift vectors away from the notebook baseline that
  `parity_check.py` asserts against.
- **Never write into `models/`.** The weight shards are hardlinks into the host
  HF cache; an in-place edit rewrites the cache for every project on the machine.
  The mount is `:ro` for that reason. To change weights, re-run the export.

## 8. Not built

- `/v1/ask` — Qwen3-VL answering over retrieved pages. The notebook's
  `answer_with_qwen3_rag` ports directly, and now has an obvious shape: a fifth
  service alongside colpali, calling retrieval for pages (~16 G of its own GPU).
- A gateway in front of retrieval and ingestion, so clients see one origin
  instead of two ports.
- Structured metadata (policy number, insured name, period) as payload fields.
  `data/strata-insurance-corpus/manifest.json` already carries per-document
  `provenance` entries and is the obvious source.
- Text+image fused queries (RRF across modalities).
