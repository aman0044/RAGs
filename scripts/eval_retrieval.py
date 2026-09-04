#!/usr/bin/env python
"""Retrieval regression against the corpus's own golden question set.

data/strata-insurance-corpus/golden.jsonl ships 671 questions with
`relevant_doc_ids`; 480 of them resolve to the 753 PDFs backfill_corpus.py
ingests. Joins on `doc_name`, which the backfill sets to the corpus doc id.

Use it to (a) fix a baseline before changing retrieval, and (b) check that the
pooled prefetch tier costs no recall -- run once with DOCRAG_ENABLE_PREFETCH=true
and once with false, on the same index.

    uv run python scripts/eval_retrieval.py --user demo --k 3
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import statistics
import time
from collections import Counter, defaultdict
from pathlib import Path

import httpx

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CORPUS = REPO_ROOT / "data" / "strata-insurance-corpus"


def load_questions(corpus: Path) -> tuple[list[dict], set[str]]:
    """Load the golden set, keeping only questions a PDF index could answer.

    Returns (questions, pdf_doc_ids); the caller needs the id set to score
    against, since relevance is defined over the whole corpus.
    """
    manifest = json.loads((corpus / "manifest.json").read_text())
    pdf_ids = {doc["doc_id"] for doc in manifest["documents"] if doc.get("format") == "pdf"}
    questions = [json.loads(line) for line in (corpus / "golden.jsonl").read_text().splitlines()]
    # Questions whose evidence is a spreadsheet or photo are unanswerable from a
    # PDF index; scoring them would just add a constant penalty.
    answerable = [q for q in questions if set(q["relevant_doc_ids"]) & pdf_ids]
    return answerable, pdf_ids


async def run_query(
    client: httpx.AsyncClient, base_url: str, headers: dict, question: str, k: int
) -> tuple[list[str], int]:
    """Run one text search, returning (retrieved corpus doc ids, server-reported ms).

    `took_ms` comes from the response rather than being timed here, so client
    concurrency does not inflate it.
    """
    response = await client.post(
        f"{base_url}/v1/search/text",
        headers=headers,
        json={"query": question, "top_k": k},
    )
    response.raise_for_status()
    body = response.json()
    # doc_name is "<corpus doc id>.pdf" as set by the backfill.
    return [hit["doc_name"].removesuffix(".pdf") for hit in body["hits"]], body["took_ms"]


async def main() -> int:
    """Score retrieval against the golden set and print recall/hit/rank-1 at k.

    Run it before and after a retrieval change: the absolute numbers matter
    less than whether they moved.
    """
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--base-url",
        default=os.environ.get("DOCRAG_RETRIEVAL_URL", "http://localhost:8000"),
        help="the retrieval service: it owns /v1/search and /v1/pages",
    )
    parser.add_argument("--user", default="demo")
    parser.add_argument("--api-key", default=os.environ.get("DOCRAG_API_KEY"))
    parser.add_argument("--corpus", type=Path, default=DEFAULT_CORPUS)
    parser.add_argument("--k", type=int, default=3)
    parser.add_argument("--limit", type=int, default=0, help="sample the first N questions")
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--out", type=Path, help="write per-question results as JSONL")
    args = parser.parse_args()

    if not args.api_key:
        parser.error("--api-key or DOCRAG_API_KEY is required")

    questions, pdf_ids = load_questions(args.corpus)
    if args.limit:
        questions = questions[: args.limit]
    headers = {"X-API-Key": args.api_key, "X-User-Id": args.user}

    print(f"evaluating {len(questions)} questions at k={args.k} against {args.base_url}")
    semaphore = asyncio.Semaphore(args.concurrency)
    records: list[dict] = []
    latencies: list[int] = []
    started = time.perf_counter()

    async with httpx.AsyncClient(timeout=120) as client:

        async def evaluate(question: dict) -> None:
            """Query one question and append its scored record."""
            async with semaphore:
                retrieved, took_ms = await run_query(
                    client, args.base_url, headers, question["question"], args.k
                )
            relevant = set(question["relevant_doc_ids"]) & pdf_ids
            hit_set = set(retrieved)
            records.append(
                {
                    "id": question["id"],
                    "query_class": question["query_class"],
                    "question": question["question"],
                    "relevant": sorted(relevant),
                    "retrieved": retrieved,
                    # recall@k: fraction of relevant docs found
                    "recall": len(relevant & hit_set) / len(relevant),
                    # hit@k: did anything relevant show up at all
                    "hit": bool(relevant & hit_set),
                    "rank1": bool(retrieved and retrieved[0] in relevant),
                }
            )
            latencies.append(took_ms)

        await asyncio.gather(*(evaluate(question) for question in questions))

    by_class: dict[str, list[dict]] = defaultdict(list)
    for record in records:
        by_class[record["query_class"]].append(record)

    print(f"\ncompleted in {time.perf_counter() - started:.0f}s\n")
    print(f"{'query_class':<14}{'n':>6}{'hit@k':>9}{'recall@k':>11}{'rank1':>8}")
    print("-" * 48)
    for name, group in sorted(by_class.items(), key=lambda kv: -len(kv[1])):
        print(
            f"{name:<14}{len(group):>6}"
            f"{statistics.mean(r['hit'] for r in group):>9.3f}"
            f"{statistics.mean(r['recall'] for r in group):>11.3f}"
            f"{statistics.mean(r['rank1'] for r in group):>8.3f}"
        )
    print("-" * 48)
    print(
        f"{'ALL':<14}{len(records):>6}"
        f"{statistics.mean(r['hit'] for r in records):>9.3f}"
        f"{statistics.mean(r['recall'] for r in records):>11.3f}"
        f"{statistics.mean(r['rank1'] for r in records):>8.3f}"
    )
    print(
        f"\nlatency ms: p50={statistics.median(latencies):.0f} "
        f"p95={sorted(latencies)[int(len(latencies) * 0.95)]:.0f} "
        f"max={max(latencies)}"
    )
    print("misses by class:", dict(Counter(r["query_class"] for r in records if not r["hit"])))

    if args.out:
        args.out.write_text("\n".join(json.dumps(r) for r in records))
        print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
