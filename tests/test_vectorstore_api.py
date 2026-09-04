"""Route-level behaviour of the vectorstore service.

This service exists to be the only holder of a Qdrant client, so its tests are
about the boundary rather than the queries: the internal token gates every
route, the tenant arrives in a header and is validated, and packed vectors are
decoded here -- exactly once, next to the client call.
"""

from __future__ import annotations

import numpy as np
import pytest
from fastapi.testclient import TestClient

from docrag.core.codec import pack
from docrag.core.config import Settings
from docrag.core.wire import INTERNAL_TOKEN_HEADER, TENANT_HEADER
from docrag.vectorstore.main import app

TOKEN = "internal-test-token"
INTERNAL = {INTERNAL_TOKEN_HEADER: TOKEN, TENANT_HEADER: "alice"}


class RecordingRepo:
    """Captures what reached the repository, without a Qdrant engine behind it."""

    def __init__(self) -> None:
        """Start with empty logs for every operation."""
        self.upserts: list[dict] = []
        self.searches: list[dict] = []
        self.pages: dict[tuple[str, str, int], dict] = {}
        self.counts = 0
        self.deleted: list[tuple[str, str]] = []
        self.tenants_wiped: list[str] = []

    def upsert_pages(self, ctx, *, doc_id, doc_name, label, page_count, pages):
        """Record the call, including decoded vector shapes."""
        self.upserts.append(
            {
                "user_id": ctx.user_id,
                "doc_id": doc_id,
                "doc_name": doc_name,
                "label": label,
                "page_count": page_count,
                # Decoded shapes: proof the packed form was unpacked here.
                "shapes": [(len(page.full), len(page.full[0])) for page in pages],
            }
        )
        return len(pages)

    def search(self, ctx, *, query_full, query_prefetch, top_k, label, doc_id):
        """Record the decoded query and return no hits."""
        self.searches.append(
            {
                "user_id": ctx.user_id,
                "full_rows": len(query_full),
                "prefetch_rows": None if query_prefetch is None else len(query_prefetch),
                "top_k": top_k,
                "label": label,
                "doc_id": doc_id,
            }
        )
        return []

    def list_documents(self, ctx, *, limit, offset=None):
        """One fixed document, with no next page."""
        return [{"doc_id": "doc-a", "doc_name": "a.pdf", "page": 1}], None

    def get_page_payload(self, ctx, doc_id, page):
        """Tenant-scoped lookup against seeded pages."""
        return self.pages.get((ctx.user_id, doc_id, page))

    def count(self, ctx, *, doc_id=None):
        """Always 7, so a test can tell a real count from a default."""
        self.counts += 1
        return 7

    def delete_document(self, ctx, doc_id):
        """Record the (tenant, doc) pair that was deleted."""
        self.deleted.append((ctx.user_id, doc_id))

    def delete_tenant(self, ctx):
        """Record which tenant was wiped."""
        self.tenants_wiped.append(ctx.user_id)

    def healthy(self):
        """Qdrant is always reachable."""
        return True


@pytest.fixture
def client(monkeypatch):
    """The vectorstore app with a recording repo in place of a Qdrant client.

    Three `get_settings` names are patched because the internal-token guard
    reads its own module-level import rather than a dependency.
    """
    settings = Settings(internal_token=TOKEN, api_key="unused")
    monkeypatch.setattr("docrag.core.config.get_settings", lambda: settings)
    monkeypatch.setattr("docrag.core.internal_auth.get_settings", lambda: settings)
    monkeypatch.setattr("docrag.vectorstore.deps.get_settings", lambda: settings)

    app.state.settings = settings
    app.state.repo = RecordingRepo()
    return TestClient(app)


def packed(rows: int) -> dict:
    """A serialised PackedArray of `rows` zero vectors, as it arrives on the wire."""
    return pack(np.zeros((rows, 128), dtype=np.float32)).model_dump()


def page_payload(page: int = 1) -> dict:
    """One page of an upsert request body, with real 1031/39-row shapes."""
    return {
        "page": page,
        "full": packed(1031),
        "pooled_rows": packed(39),
        "pooled_cols": packed(39),
        "image_path": f"pages/alice/doc-a/{page:04d}.webp",
    }


# -- the internal token gates everything -------------------------------------
@pytest.mark.parametrize(
    ("method", "path"),
    [
        ("POST", "/internal/pages/search"),
        ("POST", "/internal/pages/upsert"),
        ("GET", "/internal/documents"),
        ("GET", "/internal/documents/doc-a/pages/1"),
        ("GET", "/internal/count"),
        ("DELETE", "/internal/documents/doc-a"),
        ("DELETE", "/internal/tenant"),
    ],
)
def test_every_internal_route_requires_the_token(client, method, path):
    """This service takes its tenant from a header, so an unauthenticated caller
    reaching it would be able to name any tenant it liked."""
    response = client.request(method, path, headers={TENANT_HEADER: "alice"})
    assert response.status_code == 401


def test_a_wrong_token_is_rejected(client):
    response = client.get(
        "/internal/count", headers={INTERNAL_TOKEN_HEADER: "nope", TENANT_HEADER: "alice"}
    )
    assert response.status_code == 401


def test_a_service_with_no_token_configured_fails_closed(client, monkeypatch):
    """Refusing everything beats accepting anything that can reach the port."""
    settings = Settings(internal_token=None, api_key="unused")
    monkeypatch.setattr("docrag.core.internal_auth.get_settings", lambda: settings)
    response = client.get("/internal/count", headers=INTERNAL)
    assert response.status_code == 500


# -- the tenant header -------------------------------------------------------
def test_a_missing_tenant_header_is_rejected(client):
    response = client.get("/internal/count", headers={INTERNAL_TOKEN_HEADER: TOKEN})
    assert response.status_code == 400


def test_a_malformed_tenant_header_is_rejected(client):
    response = client.get(
        "/internal/count",
        headers={INTERNAL_TOKEN_HEADER: TOKEN, TENANT_HEADER: "../../etc"},
    )
    assert response.status_code == 400


def test_the_header_tenant_is_the_one_the_repository_sees(client):
    client.get("/internal/count", headers={INTERNAL_TOKEN_HEADER: TOKEN, TENANT_HEADER: "bob"})
    client.request(
        "POST",
        "/internal/pages/search",
        headers={INTERNAL_TOKEN_HEADER: TOKEN, TENANT_HEADER: "bob"},
        json={"query_full": packed(20), "top_k": 3},
    )
    assert app.state.repo.searches[0]["user_id"] == "bob"


def test_a_user_id_in_the_body_is_ignored_not_honoured(client):
    """The schemas carry no such field, so pydantic drops it. Asserted here too
    because this is the failure that would matter: a body-named tenant."""
    response = client.post(
        "/internal/pages/search",
        headers=INTERNAL,
        json={"query_full": packed(20), "top_k": 3, "user_id": "bob"},
    )
    assert response.status_code == 200
    assert app.state.repo.searches[0]["user_id"] == "alice"


# -- packed vectors are decoded here -----------------------------------------
def test_upsert_decodes_the_packed_multivectors(client):
    response = client.post(
        "/internal/pages/upsert",
        headers=INTERNAL,
        json={
            "doc_id": "doc-a",
            "doc_name": "a.pdf",
            "label": "policy",
            "page_count": 2,
            "pages": [page_payload(1), page_payload(2)],
        },
    )
    assert response.status_code == 200
    assert response.json() == {"upserted": 2}

    upsert = app.state.repo.upserts[0]
    assert upsert["user_id"] == "alice"
    # 1031x128 came back out of the base64 float16 exactly as it went in.
    assert upsert["shapes"] == [(1031, 128), (1031, 128)]


def test_a_malformed_packed_array_is_a_422_not_a_500(client):
    bad = packed(39)
    bad["shape"] = [1031, 128]  # claims more values than the data holds
    payload = page_payload()
    payload["full"] = bad
    response = client.post(
        "/internal/pages/upsert",
        headers=INTERNAL,
        json={
            "doc_id": "doc-a",
            "doc_name": "a.pdf",
            "label": None,
            "page_count": 1,
            "pages": [payload],
        },
    )
    assert response.status_code == 422


def test_search_relays_both_query_forms(client):
    response = client.post(
        "/internal/pages/search",
        headers=INTERNAL,
        json={
            "query_full": packed(1031),
            "query_prefetch": packed(39),
            "top_k": 5,
            "label": "policy",
            "doc_id": "doc-a",
        },
    )
    assert response.status_code == 200
    search = app.state.repo.searches[0]
    assert search["full_rows"] == 1031
    assert search["prefetch_rows"] == 39
    assert search["label"] == "policy"
    assert search["doc_id"] == "doc-a"


def test_a_text_query_omits_the_prefetch_form(client):
    client.post(
        "/internal/pages/search",
        headers=INTERNAL,
        json={"query_full": packed(20), "top_k": 3},
    )
    assert app.state.repo.searches[0]["prefetch_rows"] is None


def test_top_k_is_clamped_here_too(client):
    """Defence in depth: retrieval clamps, and so does the service it calls."""
    client.post(
        "/internal/pages/search",
        headers=INTERNAL,
        json={"query_full": packed(20), "top_k": 9999},
    )
    assert app.state.repo.searches[0]["top_k"] == Settings(api_key="x").max_top_k


# -- reads and deletes -------------------------------------------------------
def test_a_missing_page_payload_is_a_404(client):
    response = client.get("/internal/documents/doc-a/pages/1", headers=INTERNAL)
    assert response.status_code == 404


def test_a_present_page_payload_comes_back_whole(client):
    app.state.repo.pages[("alice", "doc-a", 1)] = {"doc_id": "doc-a", "page": 1}
    response = client.get("/internal/documents/doc-a/pages/1", headers=INTERNAL)
    assert response.status_code == 200
    assert response.json()["payload"]["doc_id"] == "doc-a"


def test_listing_returns_raw_payloads_for_the_caller_to_shape(client):
    body = client.get("/internal/documents", headers=INTERNAL).json()
    assert body["payloads"][0]["doc_id"] == "doc-a"
    assert body["next_offset"] is None


def test_count_and_delete_reach_the_repository(client):
    assert client.get("/internal/count", headers=INTERNAL).json() == {"count": 7}
    assert client.delete("/internal/documents/doc-a", headers=INTERNAL).status_code == 204
    assert app.state.repo.deleted == [("alice", "doc-a")]
    assert client.delete("/internal/tenant", headers=INTERNAL).status_code == 204
    assert app.state.repo.tenants_wiped == ["alice"]


def test_a_traversal_doc_id_is_rejected(client):
    response = client.delete("/internal/documents/..%2F..%2Fetc", headers=INTERNAL)
    assert response.status_code in (400, 404)
    assert app.state.repo.deleted == []


# -- ops ---------------------------------------------------------------------
def test_healthz_needs_no_token(client):
    assert client.get("/healthz").status_code == 200


def test_readyz_reports_the_qdrant_check(client):
    body = client.get("/readyz").json()
    assert body["service"] == "vectorstore"
    assert body["checks"] == {"qdrant": True}
