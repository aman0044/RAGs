"""Keeping jobs from going stale or hanging.

Four independent mechanisms, each aimed at a way a job stopped making progress
in practice:

1. `JobStore.get` reports a `running` record that has gone quiet as stalled, so
   any client can detect it without knowing arq exists.
2. The worker clears leftover `arq:in-progress` locks on startup, because arq
   refuses to re-run a locked job and the lock outlives the process that set it.
3. The colpali client retries *connection* failures (a redeploy) but never a
   5xx, and uses a short connect timeout so a dead peer is found in seconds.
4. compose gives the worker enough grace on SIGTERM to release its locks.
"""

from __future__ import annotations

import os
import pathlib
from datetime import UTC, datetime, timedelta

import httpx
import pytest

from docrag.colpali.client import ColpaliClient, ColpaliError
from docrag.core.config import Settings
from docrag.ingestion.jobs import JobStore
from docrag.ingestion.schemas import JobState


@pytest.fixture(autouse=True)
def _isolate_env(monkeypatch):
    for name in list(os.environ):
        if name.startswith("DOCRAG_"):
            monkeypatch.delenv(name, raising=False)


def settings(**overrides) -> Settings:
    return Settings(_env_file=None, api_key="x", **overrides)


# -- 1. stalled reporting -----------------------------------------------------
class FakeRedis:
    """Just enough Redis to serve one job record."""

    def __init__(self, record: dict) -> None:
        self.record = record

    async def hgetall(self, key):
        return dict(self.record)


def record(state: str, age_s: float, **extra) -> dict:
    updated = datetime.now(UTC) - timedelta(seconds=age_s)
    return {
        "job_id": "alice:abc",
        "state": state,
        "doc_id": "d",
        "doc_name": "d.pdf",
        "pages_total": "3",
        "pages_done": "1",
        "created_at": (updated - timedelta(seconds=5)).isoformat(),
        "updated_at": updated.isoformat(),
        **extra,
    }


async def get(state: str, age_s: float, stale_after_s: int = 120):
    store = JobStore(FakeRedis(record(state, age_s)), ttl_s=86400, stale_after_s=stale_after_s)
    return await store.get("alice:abc")


async def test_a_running_job_touched_recently_is_not_stalled():
    job = await get("running", age_s=1)
    assert job.stalled is False
    assert job.stale_for_s == pytest.approx(1, abs=1)


async def test_a_running_job_gone_quiet_is_reported_stalled():
    """The worker touches the record every batch flush (~0.6s), so two minutes
    of silence means it is not working -- killed, or blocked in a call."""
    job = await get("running", age_s=300)
    assert job.stalled is True
    assert job.stale_for_s > 120


async def test_state_is_left_exactly_as_the_worker_wrote_it():
    """Staleness is reported alongside `state`, not as a fifth state value, so a
    client that branches on `state` keeps working."""
    job = await get("running", age_s=300)
    assert job.state is JobState.RUNNING


@pytest.mark.parametrize("state", ["succeeded", "failed"])
async def test_terminal_states_are_never_stalled(state):
    job = await get(state, age_s=99999)
    assert job.stalled is False
    assert job.stale_for_s is None


async def test_a_queued_job_is_never_stalled():
    """Queued is legitimately untouched until a worker picks it up."""
    job = await get("queued", age_s=99999)
    assert job.stalled is False


async def test_the_threshold_is_configurable():
    assert (await get("running", age_s=30, stale_after_s=10)).stalled is True
    assert (await get("running", age_s=30, stale_after_s=60)).stalled is False


def test_the_default_threshold_leaves_room_for_a_real_batch():
    """A flush is ~0.6s at embed_batch_size=2; the threshold must not trip on
    normal work, but must be far below arq's lock window (job_timeout + 10)."""
    from docrag.ingestion.worker.settings import WorkerSettings

    assert 30 <= settings().job_stale_after_s <= 300
    assert settings().job_stale_after_s < WorkerSettings.job_timeout


# -- 2. startup lock sweep ----------------------------------------------------
class SweepRedis:
    def __init__(self, keys: list[str]) -> None:
        self.keys = list(keys)
        self.deleted: list[str] = []

    async def scan_iter(self, match: str):
        prefix = match.rstrip("*")
        for key in self.keys:
            if key.startswith(prefix):
                yield key

    async def delete(self, *keys):
        self.deleted.extend(keys)


async def test_startup_clears_leftover_locks():
    from docrag.ingestion.worker.settings import _clear_stale_locks

    redis = SweepRedis(["arq:in-progress:a", "arq:in-progress:b", "arq:queue", "docrag:job:a"])
    await _clear_stale_locks(redis)
    assert sorted(redis.deleted) == ["arq:in-progress:a", "arq:in-progress:b"]


async def test_the_sweep_only_touches_lock_keys():
    from docrag.ingestion.worker.settings import _clear_stale_locks

    redis = SweepRedis(["arq:queue", "arq:result:x", "docrag:job:y"])
    await _clear_stale_locks(redis)
    assert redis.deleted == []


def test_the_sweep_can_be_disabled_for_multiple_replicas():
    """A starting replica would clear a live sibling's locks."""
    assert settings().worker_clear_stale_locks is True
    assert settings(worker_clear_stale_locks=False).worker_clear_stale_locks is False


# -- 3. colpali client: retry connections, never 5xx --------------------------
def client_with(handler, **overrides) -> ColpaliClient:
    transport = httpx.MockTransport(handler)
    config = settings(colpali_connect_retries=2, **overrides)
    return ColpaliClient(config, client=httpx.AsyncClient(transport=transport))


async def test_a_connection_failure_is_retried_then_succeeds():
    """The common cause is colpali being redeployed mid-request."""
    attempts = []

    def handler(request):
        attempts.append(1)
        if len(attempts) < 3:
            raise httpx.ConnectError("connection refused", request=request)
        return httpx.Response(200, json={"embeddings": []})

    result = await client_with(handler).embed_queries(["x"])
    assert len(attempts) == 3
    assert result.embeddings == []


async def test_connection_failures_beyond_the_retry_budget_raise():
    def handler(request):
        raise httpx.ConnectError("refused", request=request)

    with pytest.raises(ColpaliError, match="unreachable after 3 attempt"):
        await client_with(handler).embed_queries(["x"])


async def test_a_500_is_not_retried():
    """It reached the model; repeating it just burns GPU time again."""
    attempts = []

    def handler(request):
        attempts.append(1)
        return httpx.Response(500, text="boom")

    with pytest.raises(ColpaliError, match="colpali returned 500"):
        await client_with(handler).embed_queries(["x"])
    assert len(attempts) == 1, "a 5xx must not be retried"


async def test_a_read_timeout_is_not_retried():
    attempts = []

    def handler(request):
        attempts.append(1)
        raise httpx.ReadTimeout("too slow", request=request)

    with pytest.raises(ColpaliError, match="request failed"):
        await client_with(handler).embed_queries(["x"])
    assert len(attempts) == 1


def test_the_connect_timeout_is_much_shorter_than_the_read_timeout():
    """A dead peer should be found in seconds; a real batch may queue behind
    another on colpali's single GPU lock."""
    config = settings()
    assert config.colpali_connect_timeout_s <= 10
    assert config.colpali_timeout_s <= 120, "300s let a hang hold a worker slot for 5 min"
    assert config.colpali_connect_timeout_s < config.colpali_timeout_s


# -- 4. shutdown grace --------------------------------------------------------
def test_the_worker_gets_time_to_release_its_locks_on_sigterm():
    """arq cancels in-flight jobs on SIGTERM and the cleanup releases the lock.
    Docker's default 10s grace can reach SIGKILL first, which is exactly how
    the locks got left behind."""
    compose = pathlib.Path("docker/compose.yaml").read_text()
    worker = compose.split("  ingestion-worker:", 1)[1]
    assert "stop_grace_period:" in worker.split("volumes:", 1)[0]


# -- the record round-trips every field the client needs ----------------------
async def test_rollback_and_attempt_fields_survive_the_round_trip():
    """A field added to JobStatus is useless unless `get` reads it back -- the
    first cut added them to the schema only, so the API reported max_attempts=1
    while the worker was configured for 3.
    """
    raw = record("failed", age_s=1, rolled_back="True", attempt="3", max_attempts="3")
    store = JobStore(FakeRedis(raw), ttl_s=86400)
    job = await store.get("alice:abc")
    assert job.rolled_back is True
    assert (job.attempt, job.max_attempts) == (3, 3)


async def test_a_record_the_worker_has_not_touched_yet_has_sane_defaults():
    """`create` writes no attempt bookkeeping; a queued job must not claim it
    was rolled back."""
    store = JobStore(FakeRedis(record("queued", age_s=1)), ttl_s=86400)
    job = await store.get("alice:abc")
    assert job.rolled_back is False
    assert (job.attempt, job.max_attempts) == (1, 1)
