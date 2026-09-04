"""Route-level behaviour of the ingestion service.

The write path: uploads are validated, persisted, and queued -- never embedded
inline. The tests assert the endpoint stays a 202 accept-and-enqueue, that the
tenant it writes into the job payload is the authenticated one, and that a
cross-tenant delete is a 404 rather than a leak.
"""

from __future__ import annotations

import io

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from docrag.core.config import Settings
from docrag.core.storage import LocalStorage
from docrag.ingestion.main import app
from docrag.ingestion.schemas import JobState, JobStatus
from fakes import API_KEY, AUTH, FakeStore


def pdf_bytes(pages: int = 2) -> bytes:
    """A real, openable PDF -- built with PIL to avoid a test-only dependency."""
    images = [Image.new("RGB", (200, 200), "white") for _ in range(pages)]
    buffer = io.BytesIO()
    images[0].save(buffer, format="PDF", save_all=True, append_images=images[1:])
    return buffer.getvalue()


class FakeJobs:
    """Job records in a dict instead of Redis."""

    def __init__(self) -> None:
        """Start with no records."""
        self.records: dict[str, dict] = {}

    async def create(self, job_id, *, doc_id, doc_name, pages_total=0):
        """Record a job as queued."""
        self.records[job_id] = {
            "job_id": job_id,
            "state": JobState.QUEUED,
            "doc_id": doc_id,
            "doc_name": doc_name,
            "pages_total": pages_total,
            "pages_done": 0,
        }

    async def update(self, job_id, **fields):
        """Merge fields into a record, creating it if absent."""
        self.records.setdefault(job_id, {}).update(fields)

    async def get(self, job_id):
        """Return the record as a JobStatus, or None."""
        record = self.records.get(job_id)
        return None if record is None else JobStatus(**record)


class FakeQueue:
    """Captures enqueued jobs instead of handing them to arq."""

    def __init__(self) -> None:
        """Start with an empty enqueue log."""
        self.enqueued: list[dict] = []

    async def enqueue_job(self, function, **kwargs):
        """Record the job name and its full payload, so a test can assert the tenant."""
        self.enqueued.append({"function": function, **kwargs})

    async def ping(self):
        """Redis is always reachable."""
        return True

    async def aclose(self):
        """No pool to close."""
        return None


@pytest.fixture
def client(tmp_path, monkeypatch):
    """The ingestion app with every dependency faked and storage in tmp_path.

    `app.state` is populated by hand and TestClient is not used as a context
    manager, which skips the lifespan -- it would try to reach a real Redis.
    """
    settings = Settings(storage_root=tmp_path, api_key=API_KEY)
    monkeypatch.setattr("docrag.core.config.get_settings", lambda: settings)
    monkeypatch.setattr("docrag.ingestion.deps.get_settings", lambda: settings)

    app.state.settings = settings
    app.state.store = FakeStore()
    app.state.storage = LocalStorage(settings)
    app.state.jobs = FakeJobs()
    app.state.queue = FakeQueue()
    settings.pdf_dir.mkdir(parents=True, exist_ok=True)
    settings.page_dir.mkdir(parents=True, exist_ok=True)

    return TestClient(app)


# -- auth --------------------------------------------------------------------
def test_uploads_without_an_api_key_are_rejected(client):
    response = client.post(
        "/v1/documents",
        files={"file": ("a.pdf", pdf_bytes(), "application/pdf")},
        headers={"X-User-Id": "alice"},
    )
    assert response.status_code == 401


def test_uploads_without_a_user_id_are_rejected(client):
    response = client.post(
        "/v1/documents",
        files={"file": ("a.pdf", pdf_bytes(), "application/pdf")},
        headers={"X-API-Key": API_KEY},
    )
    assert response.status_code == 401


# -- upload ------------------------------------------------------------------
def test_a_valid_pdf_is_accepted_persisted_and_queued(client):
    response = client.post(
        "/v1/documents",
        files={"file": ("policy.pdf", pdf_bytes(3), "application/pdf")},
        data={"label": "policy"},
        headers=AUTH,
    )

    assert response.status_code == 202
    body = response.json()
    assert body["state"] == "queued"
    assert body["doc_name"] == "policy.pdf"
    assert body["duplicate"] is False

    # Persisted before enqueue: the worker reads the PDF from the volume, so a
    # job that outran the write would fail on a file that is not there yet.
    assert app.state.storage.get_pdf("alice", body["doc_id"])

    job = app.state.queue.enqueued[0]
    assert job["function"] == "ingest_document"
    # The tenant in the payload is the authenticated one, not anything the
    # request body could name.
    assert job["user_id"] == "alice"
    assert job["label"] == "policy"
    assert app.state.jobs.records[body["job_id"]]["pages_total"] == 3


def test_the_same_bytes_yield_the_same_doc_id(client):
    data = pdf_bytes()
    first = client.post(
        "/v1/documents", files={"file": ("a.pdf", data, "application/pdf")}, headers=AUTH
    ).json()
    second = client.post(
        "/v1/documents", files={"file": ("renamed.pdf", data, "application/pdf")}, headers=AUTH
    ).json()
    # Content-addressed, so a re-upload overwrites in place instead of duplicating.
    assert first["doc_id"] == second["doc_id"]


def test_an_already_indexed_document_is_flagged_as_duplicate(client):
    data = pdf_bytes()
    first = client.post(
        "/v1/documents", files={"file": ("a.pdf", data, "application/pdf")}, headers=AUTH
    ).json()
    app.state.store.add("alice", first["doc_id"], 1)

    again = client.post(
        "/v1/documents", files={"file": ("a.pdf", data, "application/pdf")}, headers=AUTH
    ).json()
    assert again["duplicate"] is True


def test_an_empty_upload_is_rejected(client):
    response = client.post(
        "/v1/documents", files={"file": ("a.pdf", b"", "application/pdf")}, headers=AUTH
    )
    assert response.status_code == 422


def test_a_non_pdf_is_rejected_before_anything_is_written(client, tmp_path):
    response = client.post(
        "/v1/documents",
        files={"file": ("a.pdf", b"not a pdf at all", "application/pdf")},
        headers=AUTH,
    )
    assert response.status_code == 422
    # A junk upload must never occupy the volume.
    assert not list((tmp_path / "pdfs").rglob("*.pdf"))
    assert app.state.queue.enqueued == []


def test_an_oversized_upload_is_rejected(client, monkeypatch):
    monkeypatch.setattr(app.state.settings, "max_upload_bytes", 10)
    response = client.post(
        "/v1/documents", files={"file": ("a.pdf", pdf_bytes(), "application/pdf")}, headers=AUTH
    )
    assert response.status_code == 413


# -- list and delete ---------------------------------------------------------
def test_listing_returns_only_this_tenants_documents(client):
    app.state.store.add("alice", "doc-a", 1, doc_name="alice.pdf")
    app.state.store.add("bob", "doc-b", 1, doc_name="bob.pdf")

    body = client.get("/v1/documents", headers=AUTH).json()
    assert [doc["doc_name"] for doc in body["documents"]] == ["alice.pdf"]


def test_deleting_removes_both_the_index_entries_and_the_files(client):
    app.state.store.add("alice", "doc-a", 1)
    app.state.storage.put_pdf("alice", "doc-a", pdf_bytes())

    assert client.delete("/v1/documents/doc-a", headers=AUTH).status_code == 204
    assert app.state.store.deleted == [("alice", "doc-a")]
    assert app.state.storage.page_path("alice", "doc-a", 1) is None


def test_deleting_another_tenants_document_is_a_404(client):
    app.state.store.add("bob", "doc-b", 1)
    assert client.delete("/v1/documents/doc-b", headers=AUTH).status_code == 404
    # And nothing was touched on bob's behalf.
    assert app.state.store.deleted == []


def test_deleting_an_unknown_document_is_a_404(client):
    assert client.delete("/v1/documents/doc-nope", headers=AUTH).status_code == 404


# -- jobs --------------------------------------------------------------------
def test_a_tenant_can_poll_its_own_job(client):
    body = client.post(
        "/v1/documents", files={"file": ("a.pdf", pdf_bytes(), "application/pdf")}, headers=AUTH
    ).json()
    response = client.get(f"/v1/jobs/{body['job_id']}", headers=AUTH)
    assert response.status_code == 200
    assert response.json()["state"] == "queued"


def test_another_tenants_job_id_is_a_404(client):
    """Job ids are `<user_id>:<random>`; the prefix check runs before the lookup
    so a guessed id cannot reveal another tenant's filenames."""
    await_id = "bob:deadbeef"
    app.state.jobs.records[await_id] = {
        "job_id": await_id,
        "state": JobState.SUCCEEDED,
        "doc_id": "doc-b",
        "doc_name": "bob-secret.pdf",
    }
    assert client.get(f"/v1/jobs/{await_id}", headers=AUTH).status_code == 404


# -- the read path is genuinely absent ---------------------------------------
@pytest.mark.parametrize("path", ["/v1/search/text", "/v1/pages/doc-a/1/image"])
def test_ingestion_serves_no_search_or_page_image_routes(client, path):
    """Those belong to retrieval, which needs neither Redis nor a write mount."""
    assert client.request("GET", path, headers=AUTH).status_code == 404


# -- ops ---------------------------------------------------------------------
def test_readyz_does_not_require_colpali(client):
    """Only the worker needs the model; an upload is still worth accepting while
    the GPU restarts, because the job just waits in the queue."""
    response = client.get("/readyz")
    assert response.status_code == 200
    body = response.json()
    assert body["service"] == "ingestion"
    assert set(body["checks"]) == {"vectorstore", "redis"}
