"""Ingest job state, kept in Redis alongside the arq queue.

arq tracks completion; this tracks *progress*, which is what makes a poll
endpoint useful for a 200-page PDF.
"""

from __future__ import annotations

from datetime import UTC, datetime

from redis.asyncio import Redis

from docrag.ingestion.schemas import JobState, JobStatus

_PREFIX = "docrag:job:"


class JobStore:
    """Progress records for ingest jobs, one Redis hash each, TTL-expired."""

    def __init__(self, redis: Redis, ttl_s: int, stale_after_s: int = 120) -> None:
        """Bind to Redis. Every record written gets `ttl_s` refreshed on it.

        `stale_after_s` is how long a `running` record may go untouched before
        `get` reports it as stalled.
        """
        self._redis = redis
        self._ttl = ttl_s
        self._stale_after = stale_after_s

    @staticmethod
    def _key(job_id: str) -> str:
        """Namespace the hash key, so job records cannot collide with arq's own."""
        return f"{_PREFIX}{job_id}"

    # Jobs are namespaced by tenant so one user cannot poll another's job by
    # guessing an id.
    @staticmethod
    def scoped_id(user_id: str, job_id: str) -> str:
        """Build a tenant-prefixed job id, which is what makes the poll route safe."""
        return f"{user_id}:{job_id}"

    async def create(
        self, job_id: str, *, doc_id: str, doc_name: str, pages_total: int = 0
    ) -> None:
        """Record a job as queued.

        Written before the job is enqueued, so a client polling immediately gets
        `queued` rather than a 404.
        """
        now = datetime.now(UTC).isoformat()
        await self._write(
            job_id,
            {
                "job_id": job_id,
                "state": JobState.QUEUED.value,
                "doc_id": doc_id,
                "doc_name": doc_name,
                "pages_total": str(pages_total),
                "pages_done": "0",
                "created_at": now,
                "updated_at": now,
            },
        )

    async def update(self, job_id: str, **fields) -> None:
        """Merge fields into a job record and bump `updated_at`.

        `None` values are dropped rather than written, so a partial update
        cannot blank a field it did not mean to touch.
        """
        payload = {key: str(value) for key, value in fields.items() if value is not None}
        payload["updated_at"] = datetime.now(UTC).isoformat()
        await self._write(job_id, payload)

    async def _write(self, job_id: str, mapping: dict[str, str]) -> None:
        """Write fields and refresh the TTL in one round trip.

        Pipelined so a crash between the two cannot leave a record that never
        expires.
        """
        key = self._key(job_id)
        pipe = self._redis.pipeline()
        pipe.hset(key, mapping=mapping)
        pipe.expire(key, self._ttl)
        await pipe.execute()

    async def get(self, job_id: str) -> JobStatus | None:
        """Read a job record, or None if it never existed or has expired.

        Decodes bytes keys and values by hand: whether redis-py returns `str`
        or `bytes` depends on how the client was configured, and this store is
        handed a pool it did not build.
        """
        raw = await self._redis.hgetall(self._key(job_id))
        if not raw:
            return None
        data = {
            (k.decode() if isinstance(k, bytes) else k): (v.decode() if isinstance(v, bytes) else v)
            for k, v in raw.items()
        }
        state = JobState(data["state"])
        updated_at = _parse(data.get("updated_at"))
        # Only a `running` job can be stalled: the terminal states are final,
        # and `queued` is legitimately untouched until a worker picks it up.
        stale_for = None
        if state is JobState.RUNNING and updated_at is not None:
            stale_for = (datetime.now(UTC) - updated_at).total_seconds()

        return JobStatus(
            job_id=data["job_id"],
            state=state,
            stalled=stale_for is not None and stale_for > self._stale_after,
            stale_for_s=round(stale_for, 1) if stale_for is not None else None,
            doc_id=data.get("doc_id"),
            doc_name=data.get("doc_name"),
            pages_total=int(data.get("pages_total", 0)),
            pages_done=int(data.get("pages_done", 0)),
            # Written by the worker; absent on a record it has not picked up yet.
            rolled_back=data.get("rolled_back", "").lower() == "true",
            attempt=int(data.get("attempt", 1)),
            max_attempts=int(data.get("max_attempts", 1)),
            error=data.get("error"),
            created_at=_parse(data.get("created_at")),
            updated_at=updated_at,
        )


def _parse(value: str | None) -> datetime | None:
    """Parse a stored ISO timestamp, tolerating a record written before the field existed."""
    return datetime.fromisoformat(value) if value else None
