"""Runtime configuration. Everything is env-driven; no literals in the call sites.

One Settings class serves all four services. Which fields a service actually
reads is documented by the section comments -- splitting it per service would
mean four near-identical classes and four places to forget a field.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import AliasChoices, Field
from pydantic_settings import BaseSettings, SettingsConfigDict

# --- Collection layout ------------------------------------------------------
# The three named vectors. `colpali_full` is the 1031x128 late-interaction
# multivector used only for reranking; the two pooled vectors carry the
# HNSW-indexed first stage. These names are baked into the collection at create
# time and cannot be changed without re-embedding, so they live as constants
# rather than settings.
VEC_FULL = "colpali_full"
VEC_POOLED_ROWS = "pooled_rows"
VEC_POOLED_COLS = "pooled_cols"

# ColPali v1.3 (PaliGemma 448px backbone) geometry. Every page is hard-resized to
# 448x448, so the patch grid is a constant 32x32 = 1024 image tokens, followed by
# 7 prompt tokens ("<image><bos>Describe the image.") => 1031 vectors per page.
COLPALI_DIM = 128
IMAGE_SEQ_LEN = 1024
PATCH_GRID = 32


class Settings(BaseSettings):
    """Every setting for every service, read from `DOCRAG_*` env vars or `.env`."""

    model_config = SettingsConfigDict(
        env_file=".env", env_prefix="DOCRAG_", extra="ignore", case_sensitive=False
    )

    # --- Qdrant (vectorstore service only) ---
    qdrant_url: str = "http://qdrant:6333"
    qdrant_api_key: str | None = None
    qdrant_prefer_grpc: bool = True
    qdrant_grpc_port: int = 6334
    collection_name: str = "docrag_pages"
    search_timeout_s: int = 30
    upsert_timeout_s: int = 120

    # --- Retrieval ---
    default_top_k: int = 5
    max_top_k: int = 50
    # Candidates pulled by each pooled prefetch branch before full-MaxSim rerank.
    prefetch_k: int = 64
    # Escape hatch: skip the pooled tier and run single-stage full MaxSim.
    # Used by the prefetch-fidelity test to establish ground truth.
    enable_prefetch: bool = True

    # --- Service topology ---
    # Every cross-service call goes over HTTP to one of these. Nothing reaches
    # Qdrant except through vectorstore_url, and nothing loads ColPali except
    # the process behind colpali_url.
    colpali_url: str = "http://colpali:8001"
    # Read timeout for an embed call. A page takes ~0.3s and the service
    # serialises on one GPU lock, so this only has to cover queueing behind
    # another in-flight batch -- not a model load, since colpali does not accept
    # requests until its lifespan finishes. It was 300s, which meant a hung
    # colpali could hold a worker slot for five minutes; with max_jobs=2 that
    # stalls the whole queue.
    colpali_timeout_s: int = 60
    # Separate and short: a dead or restarting peer should be discovered in
    # seconds, not after the read timeout.
    colpali_connect_timeout_s: float = 5.0
    # Transport-level retries. A colpali restart drops in-flight connections;
    # retrying makes that a blip rather than a failed job that has to wait out
    # an arq retry cycle. Only connection errors are retried -- never a 5xx,
    # which would re-run an embed that already burned GPU time.
    colpali_connect_retries: int = 3
    vectorstore_url: str = "http://vectorstore:8002"
    vectorstore_timeout_s: int = 120
    # GPU batch size for ColPali forward passes. 4 is the notebook's VRAM valve.
    embed_batch_size: int = 4

    # --- Storage (retrieval reads, ingestion writes) ---
    storage_root: Path = Path("/data")
    page_dpi: int = 150
    page_image_format: str = "WEBP"
    page_image_quality: int = 85

    # --- Queue (ingestion service + worker only) ---
    redis_url: str = "redis://redis:6379/0"
    job_ttl_s: int = 86400
    # A job record whose `updated_at` is older than this while still `running`
    # is reported as stalled. The worker touches the record at every batch
    # flush (~0.6s at embed_batch_size=2), so a genuinely working job never
    # goes quiet this long -- but one whose worker was killed, or which is
    # blocked inside a colpali call, does. This is what lets any client detect
    # the condition without knowing anything about arq.
    job_stale_after_s: int = 120
    # On startup, drop every `arq:in-progress:*` lock. A freshly started worker
    # holds no jobs, so any lock it finds was left by a process that died
    # without cleaning up -- and arq will not re-run those jobs until the lock
    # expires (job_timeout + 10).
    #
    # Set false if you ever run more than one worker replica: a starting replica
    # would clear a live sibling's locks. Even then the damage is bounded --
    # re-ingest is idempotent -- but it wastes GPU.
    worker_clear_stale_locks: bool = True
    # How many times an ingest may be attempted before the document is reported
    # failed. Each attempt starts from zero -- a failed attempt rolls back
    # everything it wrote -- so this is re-rendering and re-embedding from
    # scratch, not resuming. Kept low for that reason. Read by both
    # WorkerSettings.max_tries and the task, so the two cannot drift.
    worker_max_tries: int = 3
    max_upload_bytes: int = 50 * 1024 * 1024

    # --- Auth: the public edge ---
    # Local dev: a shared key gates retrieval and ingestion, and X-User-Id names
    # the tenant. Swapping this for an OIDC/JWT `sub` claim is a change to the
    # two `deps.py` modules alone.
    api_key: str | None = None
    require_api_key: bool = True

    # --- Auth: service-to-service ---
    # colpali and vectorstore are internal: they are not published on a host
    # port, and they accept only callers presenting this token. The vectorstore
    # takes its tenant from a header rather than the body precisely because its
    # caller is a trusted service relaying an already-authenticated principal.
    internal_token: str | None = None
    require_internal_token: bool = True

    # --- Models (colpali service only) ---
    # `vidore/colpali-v1.3` is a 109 MB LoRA adapter, not a full model: its
    # adapter_config.json names `vidore/colpaligemma-3b-pt-448-base` (5.8 GB) as
    # the base. Loading it needs *two* sources, so these three settings separate
    # identity from the two things actually read off disk:
    #
    #   colpali_model_name   what this model IS. Reported by /healthz, logged at
    #                        startup, and used as the load source when no
    #                        explicit paths are set (i.e. via the HF cache).
    #   colpali_adapter      directory holding the LoRA. Also the source for the
    #                        tokenizer and preprocessor_config, which ship with
    #                        the adapter -- the base repo is weights only.
    #   colpali_base_model   directory holding the base weights.
    #
    # Both paths are the *leaf* directories, not their shared parent:
    #   models/colpali-v1.3/adapter   <- colpali_adapter
    #   models/colpali-v1.3/base      <- colpali_base_model
    #
    # With both set, the base is loaded by path and the adapter merged into it,
    # so nothing consults the hub, the HF cache, or the adapter config's
    # `base_model_name_or_path` (a repo id, which would send the loader straight
    # back to the cache). `scripts/export_colpali_weights.py` writes both
    # directories, hardlinking the weights out of the cache so it costs no disk.
    #
    # Left at None they resolve through the HF cache -- which is still the
    # default here because a relative path only works from one working
    # directory. docker/compose.yaml sets both explicitly for the container;
    # .env.example has the host-side values.
    colpali_model_name: str = Field(
        default="vidore/colpali-v1.3",
        # DOCRAG_COLPALI_MODEL was this field's env name before the adapter path
        # was split out; still accepted so an existing .env keeps working.
        validation_alias=AliasChoices("DOCRAG_COLPALI_MODEL_NAME", "DOCRAG_COLPALI_MODEL"),
    )
    colpali_adapter: str | None = "./models/colpali-v1.3/adapter"
    colpali_base_model: str | None = "./models/colpali-v1.3/base"
    torch_device: str = "cuda:0"

    # Hard ceiling on the GPU memory this process may take, in GiB (1024^3, the
    # unit nvidia-smi and torch report). Applied via
    # torch.cuda.set_per_process_memory_fraction, so an allocation past it
    # raises CUDA OOM instead of quietly consuming the whole device -- which
    # matters on a shared box: this host has 121 GiB and other workloads on it.
    #
    # 16 GiB against a measured ~8.7 GiB footprint (5.9 GB of weights plus the
    # CUDA context and activations at embed_batch_size=4) leaves roughly 2x
    # headroom. Raise it before raising DOCRAG_EMBED_BATCH_SIZE.
    #
    # Caveat: this bounds PyTorch's caching allocator. The CUDA context itself
    # (~150-500 MiB) and any cuBLAS/cuDNN workspaces sit outside it, so the
    # process's true device footprint is modestly above the number set here.
    # Set to None for no cap.
    gpu_memory_limit_gib: float | None = 16.0
    # "auto" is deliberately not the default: accelerate will silently offload to
    # CPU/disk and the service stays up while running ~100x slower.
    allow_cpu_fallback: bool = False

    @property
    def colpali_adapter_source(self) -> str:
        """Where the adapter and the processor files are loaded from.

        Falls back to the model name, which is what lets the repo-id path work
        with no local paths configured at all.
        """
        return self.colpali_adapter or self.colpali_model_name

    @property
    def colpali_is_local(self) -> bool:
        """True when both halves come off disk, i.e. no HF cache is involved."""
        return bool(self.colpali_base_model and self.colpali_adapter)

    @property
    def pdf_dir(self) -> Path:
        """Where source PDFs live: `<root>/pdfs/<user_id>/<doc_id>.pdf`."""
        return self.storage_root / "pdfs"

    @property
    def page_dir(self) -> Path:
        """Where rendered pages live: `<root>/pages/<user_id>/<doc_id>/0001.webp`."""
        return self.storage_root / "pages"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """The process's settings, read from the environment once.

    Cached because `Settings()` re-reads `.env` on every call, and because
    request-scoped code compares settings objects by identity in places. Tests
    monkeypatch this name rather than mutating the cache.
    """
    return Settings()
