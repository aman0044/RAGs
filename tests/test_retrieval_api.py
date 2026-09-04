"""Route-level behaviour of the retrieval service, with its two clients faked.

Covers the boundary rules that unit tests on the repository cannot: that
authentication is enforced, that a tenant cannot reach another tenant's page
images by guessing a doc_id, and that query vectors reach the vectorstore in
their packed form rather than being decoded in this process.
"""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from docrag.core.config import Settings
from docrag.core.storage import LocalStorage
from docrag.retrieval.main import app
from fakes import API_KEY, AUTH, FakeColpali, FakeStore, png_bytes


@pytest.fixture
def client(tmp_path, monkeypatch):
    """The retrieval app with both service clients faked and storage in tmp_path.

    `app.state` is populated by hand and TestClient is not used as a context
    manager, which skips the lifespan and its live dependencies.
    """
    settings = Settings(storage_root=tmp_path, api_key=API_KEY)
    monkeypatch.setattr("docrag.core.config.get_settings", lambda: settings)
    monkeypatch.setattr("docrag.retrieval.deps.get_settings", lambda: settings)

    app.state.settings = settings
    app.state.store = FakeStore()
    app.state.storage = LocalStorage(settings)
    app.state.colpali = FakeColpali()

    # Not used as a context manager: that skips the lifespan, which would try to
    # reach the real vectorstore and colpali services.
    return TestClient(app)


# -- auth --------------------------------------------------------------------
def test_requests_without_an_api_key_are_rejected(client):
    response = client.post("/v1/search/text", json={"query": "x"}, headers={"X-User-Id": "alice"})
    assert response.status_code == 401


def test_requests_without_a_user_id_are_rejected(client):
    response = client.post("/v1/search/text", json={"query": "x"}, headers={"X-API-Key": API_KEY})
    assert response.status_code == 401


def test_a_malformed_user_id_is_rejected_before_it_reaches_the_filesystem(client):
    response = client.post(
        "/v1/search/text",
        json={"query": "x"},
        headers={"X-API-Key": API_KEY, "X-User-Id": "../../etc"},
    )
    assert response.status_code == 400


# -- search ------------------------------------------------------------------
def test_text_search_returns_only_this_tenants_pages(client):
    store = app.state.store
    store.add("alice", "doc-a", 1, doc_name="alice.pdf")
    store.add("bob", "doc-b", 1, doc_name="bob.pdf")

    response = client.post("/v1/search/text", json={"query": "policy"}, headers=AUTH)

    assert response.status_code == 200
    body = response.json()
    assert body["query_kind"] == "text"
    assert [hit["doc_name"] for hit in body["hits"]] == ["alice.pdf"]
    # Page images are served by this service, under /v1/pages -- not by ingestion.
    assert body["hits"][0]["image_url"] == "/v1/pages/doc-a/1/image"


def test_text_search_drives_both_stages_with_the_full_query(client):
    client.post("/v1/search/text", json={"query": "policy"}, headers=AUTH)
    # A ~20-vector text query is cheap enough that the prefetch stage reuses it.
    search = app.state.store.last_search
    assert search["query_vectors"] == 20
    assert search["prefetch_vectors"] is None


def test_image_search_uses_the_pooled_query_for_prefetch(client):
    """A 1031-vector query against every candidate is 1031^2 dot products; the
    pooled form must carry the first stage."""
    response = client.post(
        "/v1/search/image", files={"file": ("q.png", png_bytes(), "image/png")}, headers=AUTH
    )

    assert response.status_code == 200
    assert response.json()["query_kind"] == "image"
    search = app.state.store.last_search
    assert search["query_vectors"] == 1031
    assert search["prefetch_vectors"] == 39


def test_query_vectors_reach_the_vectorstore_packed_not_decoded(client):
    """Retrieval must forward what colpali packed.

    Decoding here would turn a 264 KB payload into ~3 MB of Python lists on the
    latency-critical path, and the vectorstore would re-encode it anyway.
    """
    client.post("/v1/search/text", json={"query": "policy"}, headers=AUTH)
    # FakeStore reads .shape, which only a PackedArray has.
    assert app.state.store.last_search["query_vectors"] == 20


def test_an_empty_image_upload_is_rejected(client):
    response = client.post(
        "/v1/search/image", files={"file": ("q.png", b"", "image/png")}, headers=AUTH
    )
    assert response.status_code == 422


def test_top_k_is_clamped_to_the_configured_maximum(client):
    app.state.store.add("alice", "doc-a", 1)
    response = client.post("/v1/search/text", json={"query": "x", "top_k": 9999}, headers=AUTH)
    assert response.json()["top_k"] == Settings(api_key=API_KEY).max_top_k


def test_filters_are_passed_through_to_the_vectorstore(client):
    client.post(
        "/v1/search/text",
        json={"query": "x", "label": "policy", "doc_id": "doc-a"},
        headers=AUTH,
    )
    search = app.state.store.last_search
    assert search["label"] == "policy"
    assert search["doc_id"] == "doc-a"


# -- page images -------------------------------------------------------------
def test_a_tenant_can_fetch_its_own_page_image(client):
    app.state.store.add("alice", "doc-a", 1)
    app.state.storage.put_page("alice", "doc-a", 1, Image.new("RGB", (16, 16), "white"))

    response = client.get("/v1/pages/doc-a/1/image", headers=AUTH)
    assert response.status_code == 200


def test_another_tenants_page_image_is_indistinguishable_from_a_missing_one(client):
    """The 404 must not leak existence: bob's document is on the same disk."""
    app.state.store.add("bob", "doc-b", 1)
    app.state.storage.put_page("bob", "doc-b", 1, Image.new("RGB", (16, 16), "white"))

    response = client.get("/v1/pages/doc-b/1/image", headers=AUTH)
    assert response.status_code == 404


def test_indexed_page_with_missing_file_reports_gone_not_not_found(client):
    app.state.store.add("alice", "doc-a", 1)  # indexed, but never rendered to disk
    response = client.get("/v1/pages/doc-a/1/image", headers=AUTH)
    assert response.status_code == 410


def test_a_traversal_doc_id_is_rejected(client):
    assert client.get("/v1/pages/..%2F..%2Fetc/1/image", headers=AUTH).status_code in (400, 404)


# -- the write path is genuinely absent --------------------------------------
@pytest.mark.parametrize(
    ("method", "path"),
    [
        ("POST", "/v1/documents"),
        ("DELETE", "/v1/documents/doc-a"),
        ("GET", "/v1/jobs/alice:abc"),
    ],
)
def test_retrieval_serves_no_write_or_job_routes(client, method, path):
    """These belong to ingestion. A service with no write path cannot corrupt
    the index, and that is only true if the routes really are not mounted."""
    assert client.request(method, path, headers=AUTH).status_code == 404


# -- ops ---------------------------------------------------------------------
def test_readyz_reports_component_checks(client):
    response = client.get("/readyz")
    assert response.status_code == 200
    body = response.json()
    assert body["service"] == "retrieval"
    assert body["checks"] == {"vectorstore": True, "colpali": True}
