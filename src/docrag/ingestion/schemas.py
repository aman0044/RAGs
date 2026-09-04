"""The ingestion service's public contract."""

from __future__ import annotations

from datetime import datetime
from enum import StrEnum

from pydantic import BaseModel, Field


class JobState(StrEnum):
    """Terminal states are SUCCEEDED and FAILED; a client can stop polling on either.

    RETRYING is deliberately not terminal: the attempt failed and its partial
    work has been rolled back, but another attempt is scheduled. Reporting that
    as FAILED would tell a client the document is gone while the service is
    still working on it.
    """

    QUEUED = "queued"
    RUNNING = "running"
    RETRYING = "retrying"
    SUCCEEDED = "succeeded"
    FAILED = "failed"


class IngestAccepted(BaseModel):
    """The 202 body: what was accepted, and the id to poll for its progress."""

    job_id: str
    doc_id: str
    doc_name: str
    state: JobState = JobState.QUEUED
    duplicate: bool = Field(
        default=False,
        description="True when this exact file was already ingested by this user; "
        "re-ingest is idempotent and overwrites in place.",
    )


class JobStatus(BaseModel):
    """An ingest job's progress. `pages_done`/`pages_total` advance per batch,
    not just at the end, which is what makes polling a long PDF useful."""

    job_id: str
    state: JobState
    # `state` stays exactly what the worker wrote; staleness is reported
    # alongside it rather than as a fifth state, so a client that branches on
    # `state` keeps working. `stalled` means "still says running, but nothing
    # has touched it for job_stale_after_s" -- the worker was killed, or is
    # blocked. Either way it is not progressing, and a poll loop should stop.
    stalled: bool = False
    stale_for_s: float | None = None
    # Ingest is all-or-nothing: if any page cannot be rendered, embedded or
    # indexed, the whole document is rolled back. `rolled_back` says that has
    # happened, so a client knows the document is not partially searchable --
    # it is absent.
    rolled_back: bool = False
    attempt: int = 1
    max_attempts: int = 1
    doc_id: str | None = None
    doc_name: str | None = None
    pages_total: int = 0
    pages_done: int = 0
    error: str | None = None
    created_at: datetime | None = None
    updated_at: datetime | None = None
