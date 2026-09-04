"""Ingest job status."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, status

from docrag.ingestion.deps import JobsDep, TenantDep
from docrag.ingestion.schemas import JobStatus

router = APIRouter(prefix="/v1/jobs", tags=["jobs"])


@router.get("/{job_id}", response_model=JobStatus)
async def get_job(tenant: TenantDep, jobs: JobsDep, job_id: str) -> JobStatus:
    """Poll one ingest job's progress.

    Reports pages done against pages total, which for a 200-page PDF is the
    difference between a useful endpoint and one that only ever says "running".
    """
    # Job ids are `<user_id>:<random>`. Checking the prefix before the lookup
    # means a guessed id cannot reveal another tenant's filenames.
    if not job_id.startswith(f"{tenant.user_id}:"):
        raise HTTPException(status.HTTP_404_NOT_FOUND, "job not found")

    job = await jobs.get(job_id)
    if job is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "job not found")
    return job
