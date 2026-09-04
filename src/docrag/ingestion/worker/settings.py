"""arq worker entrypoint: `arq docrag.ingestion.worker.settings.WorkerSettings`.

Same image as the ingestion API, separate process. It holds no Qdrant client and
no model -- both are reached over HTTP -- so the only heavy thing in it is the
PDF renderer.
"""

from __future__ import annotations

import logging

from arq.connections import RedisSettings
from arq.constants import in_progress_key_prefix

from docrag.colpali.client import ColpaliClient
from docrag.core.config import get_settings
from docrag.core.storage import LocalStorage
from docrag.ingestion.jobs import JobStore
from docrag.ingestion.worker.tasks import ingest_document
from docrag.vectorstore.client import VectorStoreClient

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
log = logging.getLogger(__name__)


async def startup(ctx: dict) -> None:
    """Build the clients once per worker and stash them in the arq context.

    Per worker, not per job: each client owns a connection pool, and jobs here
    run in the thousands. `ctx["redis"]` is arq's own pool, reused for job
    records rather than opening a second one.
    """
    settings = get_settings()
    ctx["settings"] = settings
    ctx["store"] = VectorStoreClient(settings)
    ctx["storage"] = LocalStorage(settings)
    ctx["colpali"] = ColpaliClient(settings)
    ctx["jobs"] = JobStore(ctx["redis"], settings.job_ttl_s, settings.job_stale_after_s)
    if settings.worker_clear_stale_locks:
        await _clear_stale_locks(ctx["redis"])


async def _clear_stale_locks(redis) -> None:
    """Drop `arq:in-progress:*` locks left by a process that died mid-job.

    This worker has just started, so it owns no jobs: any lock present was left
    behind by a predecessor that was killed before it could clean up. arq will
    not re-run those jobs until the lock expires (`job_timeout + 10`), and their
    records sit at `running` the whole time -- which looks, to any client, like
    slow progress rather than a stall.

    `scan_iter` rather than KEYS so this stays cheap on a busy Redis. Safe to do
    unconditionally with one replica; see `worker_clear_stale_locks` for the
    multi-replica caveat.
    """
    stale = [key async for key in redis.scan_iter(match=f"{in_progress_key_prefix}*")]
    if not stale:
        return
    await redis.delete(*stale)
    log.warning(
        "cleared %d stale arq in-progress lock(s) left by a previous worker; "
        "those jobs can now be retried immediately",
        len(stale),
    )


async def shutdown(ctx: dict) -> None:
    """Close both service clients. arq's own Redis pool is not ours to close."""
    await ctx["colpali"].aclose()
    await ctx["store"].aclose()


class WorkerSettings:
    """arq's configuration object, discovered by name on the command line."""

    functions = [ingest_document]
    # Kept in config so `ingest_document` can tell a retryable attempt from the
    # last one, and report RETRYING versus FAILED accordingly.
    max_tries = get_settings().worker_max_tries
    on_startup = startup
    on_shutdown = shutdown
    redis_settings = RedisSettings.from_dsn(get_settings().redis_url)
    # One GPU, one colpali instance: extra concurrency here just queues on that
    # service's lock while holding PDFs in memory.
    max_jobs = 2
    # Also the blast radius of an abandoned job, not just a timeout: arq derives
    # `in_progress_timeout_s = job_timeout + 10`, and a worker killed mid-job
    # (a `docker compose up -d colpali` restarts this container too, via
    # depends_on) leaves its `arq:in-progress:<id>` lock behind. arq then refuses
    # to re-run that job until the lock expires, while the job record sits at
    # `running` and a polling client sees no progress at all.
    #
    # At 3600 that was an hour of limbo per interrupted job. 900 keeps a real
    # margin -- a 200-page PDF is ~60s at embed_batch_size=2 -- while capping
    # the limbo at 15 minutes. Clearing the locks recovers immediately:
    #   docker exec docrag-redis-1 sh -c \
    #     'for k in $(redis-cli --raw KEYS "arq:in-progress:*"); do redis-cli DEL "$k"; done'
    # Safe to do, because re-ingest is idempotent (derived point ids).
    job_timeout = 900
    keep_result = 3600
