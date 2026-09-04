"""The ingest pipeline as a unit: PDF -> images -> colpali -> vectorstore.

The worker is a service in its own right now, and the properties worth pinning
are the ones a restart or a crash would otherwise silently break: pages are
persisted before they are embedded, batches flush at the configured size,
progress is reported as it goes, and the packed vectors are relayed rather than
decoded.
"""

from __future__ import annotations

import io

import pytest
from PIL import Image

from docrag.core.config import Settings
from docrag.core.storage import LocalStorage
from docrag.ingestion.schemas import JobState
from arq.worker import Retry

from docrag.ingestion.worker.tasks import ingest_document
from fakes import FakeColpali


def pdf_bytes(pages: int) -> bytes:
    """A real, openable multi-page PDF -- built with PIL to avoid a test-only dependency."""
    images = [Image.new("RGB", (200, 200), "white") for _ in range(pages)]
    buffer = io.BytesIO()
    images[0].save(buffer, format="PDF", save_all=True, append_images=images[1:])
    return buffer.getvalue()


class RecordingStore:
    """Captures each upsert batch, including the vectors' wire form.

    Also tracks deletes and serves `count`, because ingest is all-or-nothing:
    every attempt clears the doc first, and the final page count is verified
    against Qdrant before the job is called successful.
    """

    def __init__(self) -> None:
        """Start with no batches recorded."""
        self.batches: list[dict] = []
        self.deletes: list[str] = []
        # Pages the store "holds", so count() can reflect the upserts.
        self.indexed: set[tuple[str, int]] = set()

    async def delete_document(self, ctx, doc_id):
        """Drop every page of the document, as the real client does."""
        self.deletes.append(doc_id)
        self.indexed = {k for k in self.indexed if k[0] != doc_id}

    async def count(self, ctx, *, doc_id=None):
        """How many pages are indexed, optionally for one document."""
        return sum(1 for d, _ in self.indexed if doc_id is None or d == doc_id)

    async def upsert_pages(self, ctx, *, doc_id, doc_name, label, page_count, pages):
        """Record the batch. Reads `.shape`/`.dtype`, which only a PackedArray has."""
        self.indexed |= {(doc_id, page.page) for page in pages}
        self.batches.append(
            {
                "user_id": ctx.user_id,
                "doc_id": doc_id,
                "doc_name": doc_name,
                "label": label,
                "page_count": page_count,
                "pages": [page.page for page in pages],
                # PackedArray, not a decoded list: the worker must not unpack.
                "shapes": [tuple(page.full.shape) for page in pages],
                "dtypes": [page.full.dtype for page in pages],
            }
        )
        return len(pages)


class RecordingJobs:
    """Captures progress updates in order, so a test can assert the sequence."""

    def __init__(self) -> None:
        """Start with no updates recorded."""
        self.updates: list[dict] = []

    async def update(self, job_id, **fields):
        """Append one update verbatim."""
        self.updates.append(fields)


@pytest.fixture
def ctx(tmp_path, monkeypatch):
    """An arq job context with faked services and `embed_batch_size=2`.

    A batch size of 2 over an odd page count is what exposes flush boundaries:
    with the default 4, a short test PDF would only ever flush once.
    """
    settings = Settings(storage_root=tmp_path, api_key="x", embed_batch_size=2)
    monkeypatch.setattr("docrag.core.config.get_settings", lambda: settings)
    monkeypatch.setattr("docrag.ingestion.worker.tasks.get_settings", lambda: settings)
    storage = LocalStorage(settings)
    return {
        "settings": settings,
        "storage": storage,
        "store": RecordingStore(),
        "colpali": FakeColpali(),
        "jobs": RecordingJobs(),
    }


async def test_a_document_is_rendered_embedded_and_indexed(ctx):
    ctx["storage"].put_pdf("alice", "doc-a", pdf_bytes(5))

    result = await ingest_document(
        ctx, job_id="alice:1", user_id="alice", doc_id="doc-a", doc_name="a.pdf", label="policy"
    )

    assert result == {"doc_id": "doc-a", "pages": 5}
    # embed_batch_size=2 over 5 pages: 2 + 2 + 1, so no page is held back and
    # nothing is embedded twice.
    assert [batch["pages"] for batch in ctx["store"].batches] == [[1, 2], [3, 4], [5]]
    assert all(batch["page_count"] == 5 for batch in ctx["store"].batches)
    assert all(batch["label"] == "policy" for batch in ctx["store"].batches)


async def test_the_tenant_comes_from_the_job_payload_only(ctx):
    ctx["storage"].put_pdf("bob", "doc-b", pdf_bytes(1))
    await ingest_document(ctx, job_id="bob:1", user_id="bob", doc_id="doc-b", doc_name="b.pdf")
    assert ctx["store"].batches[0]["user_id"] == "bob"


async def test_vectors_reach_the_vectorstore_still_packed(ctx):
    """Decoding here would cost ~3 MB of Python lists per page, and the
    vectorstore would only have to re-encode them for the Qdrant client."""
    ctx["storage"].put_pdf("alice", "doc-a", pdf_bytes(1))
    await ingest_document(ctx, job_id="alice:1", user_id="alice", doc_id="doc-a", doc_name="a.pdf")
    batch = ctx["store"].batches[0]
    assert batch["shapes"] == [(1031, 128)]
    assert batch["dtypes"] == ["float16"]


async def test_page_images_are_on_disk_before_embedding_is_attempted(ctx):
    """A page image that survives a colpali crash means a retry skips
    re-rendering, which on a 200-page PDF is minutes of CPU."""
    ctx["storage"].put_pdf("alice", "doc-a", pdf_bytes(3))
    await ingest_document(ctx, job_id="alice:1", user_id="alice", doc_id="doc-a", doc_name="a.pdf")
    for page in (1, 2, 3):
        assert ctx["storage"].page_path("alice", "doc-a", page) is not None


async def test_progress_is_reported_per_batch_not_only_at_the_end(ctx):
    """A 200-page PDF is minutes long; a poll endpoint that only ever says 0 or
    done is not worth having."""
    ctx["storage"].put_pdf("alice", "doc-a", pdf_bytes(5))
    await ingest_document(ctx, job_id="alice:1", user_id="alice", doc_id="doc-a", doc_name="a.pdf")
    done = [update["pages_done"] for update in ctx["jobs"].updates if "pages_done" in update]
    assert done == [2, 4, 5, 5]
    assert ctx["jobs"].updates[0]["state"] == JobState.RUNNING.value
    assert ctx["jobs"].updates[-1]["state"] == JobState.SUCCEEDED.value


async def test_an_unreadable_pdf_fails_without_burning_retries(ctx):
    """It will never parse, so arq must not schedule more attempts: the task
    returns rather than raising, and the record says failed."""
    ctx["storage"].put_pdf("alice", "doc-a", b"not a pdf")

    result = await ingest_document(
        ctx, job_id="alice:1", user_id="alice", doc_id="doc-a", doc_name="a.pdf"
    )

    assert result["failed"] is True and result["rolled_back"] is True
    failure = ctx["jobs"].updates[-1]
    assert failure["state"] == JobState.FAILED.value
    assert failure["rolled_back"] is True
    assert "invalid PDF" in failure["error"]
    # An unparseable upload keeps nothing at all, source included.
    assert ctx["storage"].page_path("alice", "doc-a", 1) is None
    with pytest.raises(OSError):
        ctx["storage"].get_pdf("alice", "doc-a")


async def test_a_vectorstore_failure_is_recorded_on_the_job(ctx):
    """The worker must not fail silently: an unreachable vectorstore has to show
    up where the client is polling, not only in the container logs."""
    ctx["store"] = _BrokenStore()
    ctx["storage"].put_pdf("alice", "doc-a", pdf_bytes(1))

    with pytest.raises(RuntimeError):
        await ingest_document(
            ctx, job_id="alice:1", user_id="alice", doc_id="doc-a", doc_name="a.pdf"
        )
    failure = ctx["jobs"].updates[-1]
    assert "vectorstore unreachable" in failure["error"]


class _BrokenStore(RecordingStore):
    """Upserts always fail; deletes still work, so rollback can be observed."""

    async def upsert_pages(self, *args, **kwargs):
        """Always raise, as an unreachable vectorstore would."""
        raise RuntimeError("vectorstore unreachable: connection refused")


# -- arq configuration that only shows up as an operational failure -----------
def test_job_timeout_bounds_the_stale_lock_window():
    """arq derives `in_progress_timeout_s = job_timeout + 10`.

    A worker killed mid-job leaves its `arq:in-progress:<id>` lock behind, and
    arq then refuses to re-run that job until the lock expires -- while the job
    record sits at "running" and a polling client sees no progress at all. So
    job_timeout is not only a timeout: it is how long an interrupted job stays
    un-retryable. At 3600 that was an hour of limbo per job.
    """
    from docrag.ingestion.worker.settings import WorkerSettings

    assert WorkerSettings.job_timeout <= 900, (
        "job_timeout is also the stale-lock window; keep it tight enough that an "
        "interrupted job recovers in minutes, not an hour"
    )
    # Still has to comfortably exceed a real document: ~0.3s/page measured at
    # embed_batch_size=2, so a 200-page PDF is ~60s.
    assert WorkerSettings.job_timeout >= 300


def test_the_worker_does_not_depend_on_colpali_at_startup():
    """`depends_on: colpali` made compose restart this container whenever colpali
    was recreated, abandoning in-flight jobs for no benefit -- the worker already
    tolerates colpali being down, because the job fails and arq retries."""
    import pathlib

    compose = pathlib.Path("docker/compose.yaml").read_text()
    worker_block = compose.split("  ingestion-worker:", 1)[1]
    depends = worker_block.split("depends_on:", 1)[1].split("volumes:", 1)[0]
    assert "colpali:" not in depends, "the worker should not be gated on colpali"
    assert "vectorstore:" in depends and "redis:" in depends


async def run_until_failure(ctx, **kwargs) -> dict:
    """Run the task expecting it to fail; return the last job update.

    Which exception escapes depends on whether a retry is scheduled (arq's
    `Retry`) or this was the final attempt (the original error). The record
    carries the original cause in both cases, so assert on that.
    """
    payload = {"job_id": "alice:1", "user_id": "alice", "doc_id": "doc-a", "doc_name": "a.pdf"}
    with pytest.raises(Exception):
        await ingest_document(ctx, **{**payload, **kwargs})
    return ctx["jobs"].updates[-1]


# -- all-or-nothing: a failed page rolls the whole document back --------------
async def test_a_failure_partway_through_removes_every_indexed_page(ctx):
    """The point of the whole design: retrieval must never return some pages of
    a document and silently miss the rest, because nothing in a hit says the
    document is incomplete."""
    store = ctx["store"]

    class FailsOnThirdBatch(RecordingStore):
        async def upsert_pages(self, tenant, **kwargs):
            if len(self.batches) >= 2:
                raise RuntimeError("colpali returned 500")
            return await RecordingStore.upsert_pages(self, tenant, **kwargs)

    ctx["store"] = store = FailsOnThirdBatch()
    ctx["storage"].put_pdf("alice", "doc-a", pdf_bytes(6))

    with pytest.raises(RuntimeError):
        await ingest_document(
            ctx, job_id="alice:1", user_id="alice", doc_id="doc-a", doc_name="a.pdf"
        )

    # Two batches of 2 landed before the failure; none may survive it.
    assert len(store.batches) == 2
    assert await store.count(None, doc_id="doc-a") == 0
    assert "doc-a" in store.deletes


async def test_the_rendered_pages_are_removed_too(ctx):
    """Orphaned page images would be served as 410s forever and never reclaimed."""
    ctx["store"] = _BrokenStore()
    ctx["storage"].put_pdf("alice", "doc-a", pdf_bytes(3))

    with pytest.raises(RuntimeError):
        await ingest_document(
            ctx, job_id="alice:1", user_id="alice", doc_id="doc-a", doc_name="a.pdf"
        )

    for page in (1, 2, 3):
        assert ctx["storage"].page_path("alice", "doc-a", page) is None


async def test_the_source_pdf_survives_a_retryable_failure(ctx):
    """Attempt 2 has to re-render, so rolling the PDF away would guarantee the
    retry fails too."""
    ctx["store"] = _BrokenStore()
    ctx["storage"].put_pdf("alice", "doc-a", pdf_bytes(1))

    with pytest.raises(RuntimeError):
        await ingest_document(
            ctx, job_id="alice:1", user_id="alice", doc_id="doc-a", doc_name="a.pdf"
        )
    assert ctx["storage"].get_pdf("alice", "doc-a"), "the retry needs the source"


async def test_the_source_pdf_is_dropped_on_the_last_attempt(ctx):
    """Nothing will read it again, and leaving it would leak disk per failure."""
    ctx["store"] = _BrokenStore()
    ctx["storage"].put_pdf("alice", "doc-a", pdf_bytes(1))
    ctx["job_try"] = ctx["settings"].worker_max_tries

    with pytest.raises(RuntimeError):
        await ingest_document(
            ctx, job_id="alice:1", user_id="alice", doc_id="doc-a", doc_name="a.pdf"
        )
    with pytest.raises(OSError):
        ctx["storage"].get_pdf("alice", "doc-a")


# -- the client is told the difference ---------------------------------------
async def test_a_retryable_attempt_reports_retrying_not_failed(ctx):
    """Saying FAILED while another attempt is scheduled tells the client the
    document is gone when the service is still working on it."""
    ctx["store"] = _BrokenStore()
    ctx["storage"].put_pdf("alice", "doc-a", pdf_bytes(1))
    ctx["job_try"] = 1

    # arq only re-runs a job for Retry; a plain exception is terminal to it. So
    # a RETRYING record is only honest if this is what escapes.
    with pytest.raises(Retry):
        await ingest_document(
            ctx, job_id="alice:1", user_id="alice", doc_id="doc-a", doc_name="a.pdf"
        )
    update = ctx["jobs"].updates[-1]
    assert update["state"] == JobState.RETRYING.value
    assert update["rolled_back"] is True
    assert update["pages_done"] == 0, "a rolled-back attempt has indexed nothing"


async def test_the_last_attempt_reports_failed(ctx):
    ctx["store"] = _BrokenStore()
    ctx["storage"].put_pdf("alice", "doc-a", pdf_bytes(1))
    ctx["job_try"] = ctx["settings"].worker_max_tries

    # The last attempt must NOT ask arq for another one; the original error
    # escapes so the failure is recorded against its real cause.
    with pytest.raises(RuntimeError) as exc:
        await ingest_document(
            ctx, job_id="alice:1", user_id="alice", doc_id="doc-a", doc_name="a.pdf"
        )
    assert not isinstance(exc.value, Retry), "no retry may be scheduled on the last attempt"
    assert ctx["jobs"].updates[-1]["state"] == JobState.FAILED.value


async def test_the_attempt_number_is_reported(ctx):
    """So a client can tell "still trying, 2 of 3" from "gave up"."""
    ctx["storage"].put_pdf("alice", "doc-a", pdf_bytes(1))
    ctx["job_try"] = 2
    await ingest_document(ctx, job_id="alice:1", user_id="alice", doc_id="doc-a", doc_name="a.pdf")
    first = ctx["jobs"].updates[0]
    assert first["attempt"] == 2
    assert first["max_attempts"] == ctx["settings"].worker_max_tries


# -- gaps are detected rather than trusted -----------------------------------
async def test_a_short_upsert_fails_the_document(ctx):
    """If the vectorstore writes fewer points than pages sent, that is a gap."""

    class ShortWriter(RecordingStore):
        async def upsert_pages(self, tenant, **kwargs):
            await RecordingStore.upsert_pages(self, tenant, **kwargs)
            return len(kwargs["pages"]) - 1  # claims one fewer

    ctx["store"] = ShortWriter()
    ctx["storage"].put_pdf("alice", "doc-a", pdf_bytes(2))

    update = await run_until_failure(ctx)
    assert "upsert wrote" in update["error"]
    assert update["rolled_back"] is True
    assert await ctx["store"].count(None, doc_id="doc-a") == 0


async def test_a_final_count_mismatch_fails_the_document(ctx):
    """Every upsert can report success and Qdrant still hold fewer points --
    verify the end state rather than trusting the writes."""

    class LosesAPage(RecordingStore):
        async def count(self, ctx_, *, doc_id=None):
            return max(0, await RecordingStore.count(self, ctx_, doc_id=doc_id) - 1)

    ctx["store"] = LosesAPage()
    ctx["storage"].put_pdf("alice", "doc-a", pdf_bytes(3))

    update = await run_until_failure(ctx)
    assert "Qdrant holds" in update["error"]
    assert update["rolled_back"] is True


async def test_every_attempt_starts_from_a_clean_slate(ctx):
    """A previous attempt killed mid-flight leaves no rollback, and derived point
    ids would only overwrite the pages this attempt reaches."""
    ctx["storage"].put_pdf("alice", "doc-a", pdf_bytes(2))
    store = ctx["store"]
    store.indexed = {("doc-a", 7), ("doc-a", 8)}  # residue from a longer run

    await ingest_document(ctx, job_id="alice:1", user_id="alice", doc_id="doc-a", doc_name="a.pdf")

    assert store.deletes[0] == "doc-a", "the attempt must clear the doc first"
    assert await store.count(None, doc_id="doc-a") == 2, "only this run's pages remain"


async def test_a_rollback_failure_does_not_mask_the_original_error(ctx):
    """The client needs the cause, not whatever went wrong while cleaning up.

    The store here lets the clean-slate delete through and fails only the
    rollback one, which is the ordering that actually exercises `_roll_back`'s
    exception handling.
    """

    class DeleteFailsOnRollback(_BrokenStore):
        async def delete_document(self, ctx_, doc_id):
            self.deletes.append(doc_id)
            if len(self.deletes) > 1:  # the first is the clean slate
                raise RuntimeError("vectorstore also down for deletes")

    ctx["store"] = DeleteFailsOnRollback()
    ctx["storage"].put_pdf("alice", "doc-a", pdf_bytes(1))

    update = await run_until_failure(ctx)
    assert "connection refused" in update["error"], (
        "the rollback's own failure must not replace the cause"
    )


async def test_an_attempt_aborts_if_it_cannot_guarantee_a_clean_slate(ctx):
    """If the pre-flight delete fails we cannot know the document is empty, so
    the attempt must not render or embed anything on top of unknown state."""

    class DeleteAlwaysFails(RecordingStore):
        async def delete_document(self, ctx_, doc_id):
            raise RuntimeError("vectorstore down for deletes")

    ctx["store"] = store = DeleteAlwaysFails()
    ctx["storage"].put_pdf("alice", "doc-a", pdf_bytes(3))

    update = await run_until_failure(ctx)
    assert "down for deletes" in update["error"]
    assert store.batches == [], "nothing should have been embedded"
    assert ctx["storage"].page_path("alice", "doc-a", 1) is None, "nothing rendered"


async def test_the_retry_is_deferred_with_a_backoff(ctx):
    """A colpali redeploy takes ~40s; retrying instantly would just fail again."""
    ctx["store"] = _BrokenStore()
    ctx["storage"].put_pdf("alice", "doc-a", pdf_bytes(1))
    ctx["job_try"] = 1

    with pytest.raises(Retry) as exc:
        await ingest_document(
            ctx, job_id="alice:1", user_id="alice", doc_id="doc-a", doc_name="a.pdf"
        )
    assert exc.value.defer_score and exc.value.defer_score > 0
