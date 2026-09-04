#!/usr/bin/env python
"""Ingest the strata insurance corpus through the running API.

Reads from the git clone at data/strata-insurance-corpus rather than the HF
dataset, because the clone carries manifest.json -- which gives every PDF a
stable corpus id (DOC-C-1000-ADJ) that golden.jsonl references. The HF dataset
only exposes row indices, so a retrieval eval cannot be joined to it.

The corpus doc id is sent as the upload filename, so it lands in the `doc_name`
payload field and eval_retrieval.py can join on it. `doc_id` in Qdrant remains
the content hash, as for any other upload.

    uv run python scripts/backfill_corpus.py --user demo
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import time
from pathlib import Path

import httpx

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CORPUS = REPO_ROOT / "data" / "strata-insurance-corpus"


def load_manifest(corpus: Path) -> list[dict]:
    """The corpus's PDF documents. Non-PDF entries have no path into this index."""
    manifest = json.loads((corpus / "manifest.json").read_text())
    return [doc for doc in manifest["documents"] if doc.get("format") == "pdf"]


async def upload(
    client: httpx.AsyncClient, base_url: str, headers: dict, corpus: Path, doc: dict
) -> tuple[str, str | None]:
    """Upload one PDF and return (doc_id, job_id), or (doc_id, None) on failure.

    Failure is returned rather than raised so one bad document does not abort a
    753-file backfill; the caller reports it and carries on.
    """
    path = corpus / doc["path"]
    # docs/<label>/<file>.pdf -- label matches the notebook's claim/identity/policy.
    label = doc["path"].split("/")[1]
    response = await client.post(
        f"{base_url}/v1/documents",
        headers=headers,
        files={"file": (f"{doc['doc_id']}.pdf", path.read_bytes(), "application/pdf")},
        data={"label": label},
    )
    if response.status_code != 202:
        return doc["doc_id"], None
    return doc["doc_id"], response.json()["job_id"]


async def main() -> int:
    """Upload the corpus concurrently, then wait for every job to finish.

    Two phases because ingest is async: the API accepts far faster than the
    single GPU can drain the queue, so the useful exit code is one that reflects
    what actually got indexed, not what got accepted.
    """
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--base-url",
        default=os.environ.get("DOCRAG_INGESTION_URL", "http://localhost:8003"),
        help="the ingestion service: it owns /v1/documents and /v1/jobs",
    )
    parser.add_argument("--user", default="demo")
    parser.add_argument("--api-key", default=os.environ.get("DOCRAG_API_KEY"))
    parser.add_argument("--corpus", type=Path, default=DEFAULT_CORPUS)
    parser.add_argument("--limit", type=int, default=0, help="ingest only the first N (smoke test)")
    parser.add_argument("--concurrency", type=int, default=8)
    args = parser.parse_args()

    if not args.api_key:
        parser.error("--api-key or DOCRAG_API_KEY is required")
    if not args.corpus.is_dir():
        parser.error(f"corpus not found at {args.corpus}")

    docs = load_manifest(args.corpus)
    if args.limit:
        docs = docs[: args.limit]
    headers = {"X-API-Key": args.api_key, "X-User-Id": args.user}
    print(f"uploading {len(docs)} PDFs as user {args.user!r} -> {args.base_url}")

    semaphore = asyncio.Semaphore(args.concurrency)
    jobs: dict[str, str] = {}
    started = time.perf_counter()

    async with httpx.AsyncClient(timeout=120) as client:

        async def bounded(doc: dict) -> None:
            """Upload one document under the concurrency semaphore."""
            async with semaphore:
                doc_id, job_id = await upload(client, args.base_url, headers, args.corpus, doc)
                if job_id:
                    jobs[doc_id] = job_id
                else:
                    print(f"  ! upload failed: {doc_id}", file=sys.stderr)

        await asyncio.gather(*(bounded(doc) for doc in docs))
        print(
            f"queued {len(jobs)} jobs in {time.perf_counter() - started:.1f}s; waiting for the worker"
        )

        pending = dict(jobs)
        failed: list[str] = []
        while pending:
            await asyncio.sleep(5)
            for doc_id, job_id in list(pending.items()):
                response = await client.get(f"{args.base_url}/v1/jobs/{job_id}", headers=headers)
                if response.status_code != 200:
                    continue
                state = response.json()["state"]
                if state == "succeeded":
                    del pending[doc_id]
                elif state == "failed":
                    failed.append(f"{doc_id}: {response.json().get('error', '')[:160]}")
                    del pending[doc_id]
            print(f"  {len(jobs) - len(pending)}/{len(jobs)} done", end="\r", flush=True)

    elapsed = time.perf_counter() - started
    print(f"\nfinished in {elapsed:.0f}s ({len(jobs) - len(failed)} ok, {len(failed)} failed)")
    for line in failed[:20]:
        print("  !", line, file=sys.stderr)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
