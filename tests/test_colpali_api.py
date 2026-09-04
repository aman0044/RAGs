"""The colpali service's HTTP surface.

Two properties, both learned from a live failure: `/healthz` must be reachable
without the internal token (docker's healthcheck has none, and a gated healthz
left the container permanently unhealthy while the model sat loaded on the GPU),
and every embedding route must require it.
"""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from docrag.colpali import main as colpali_main
from docrag.colpali.schemas import ColpaliHealth
from docrag.core.config import Settings
from docrag.core.wire import INTERNAL_TOKEN_HEADER

TOKEN = "internal-test-token"


class FakeEmbedder:
    """A loaded model, without loading one."""

    ready = True

    def health(self) -> ColpaliHealth:
        return ColpaliHealth(
            status="ok",
            model="vidore/colpali-v1.3",
            device="cuda:0",
            dtype="torch.bfloat16",
            resident_on_gpu=True,
        )


@pytest.fixture
def client(monkeypatch):
    """The real app with the guard live, but no weights behind it."""
    settings = Settings(api_key="unused", internal_token=TOKEN)
    monkeypatch.setattr("docrag.core.internal_auth.get_settings", lambda: settings)
    monkeypatch.setattr(colpali_main, "embedder", FakeEmbedder())
    # Not a context manager: that would run the lifespan and load 6 GB.
    return TestClient(colpali_main.app)


# -- /healthz is public ------------------------------------------------------
def test_healthz_needs_no_token(client):
    """Docker's healthcheck has no token. When this regressed, the container
    never became healthy and retrieval reported colpali down."""
    response = client.get("/healthz")
    assert response.status_code == 200, response.text
    assert response.json()["resident_on_gpu"] is True


def test_healthz_still_works_when_a_token_is_sent(client):
    """The retrieval and worker clients send it on every request."""
    response = client.get("/healthz", headers={INTERNAL_TOKEN_HEADER: TOKEN})
    assert response.status_code == 200


def test_healthz_ignores_a_wrong_token(client):
    """It is not a credential check, so a bad one must not turn into a 401 --
    that would make the healthcheck depend on config it cannot see."""
    assert client.get("/healthz", headers={INTERNAL_TOKEN_HEADER: "wrong"}).status_code == 200


# -- every embed route is guarded --------------------------------------------
@pytest.mark.parametrize("path", ["/embed/pages", "/embed/queries", "/embed/query_image"])
def test_embed_routes_require_the_token(client, path):
    assert client.post(path).status_code == 401


@pytest.mark.parametrize("path", ["/embed/pages", "/embed/queries", "/embed/query_image"])
def test_embed_routes_reject_a_wrong_token(client, path):
    assert client.post(path, headers={INTERNAL_TOKEN_HEADER: "wrong"}).status_code == 401


def test_a_valid_token_gets_past_the_guard_to_validation(client):
    """401 must give way to 422: proof the guard passed rather than the route
    simply rejecting everything."""
    response = client.post("/embed/queries", headers={INTERNAL_TOKEN_HEADER: TOKEN}, json={})
    assert response.status_code == 422


# -- the paths themselves are part of the contract ---------------------------
def test_the_route_paths_are_unchanged():
    """Moving the guard onto a router must not move the URLs -- compose, the
    client and parity_check.py all hardcode them."""
    paths = set(colpali_main.app.openapi()["paths"])
    assert paths == {"/healthz", "/embed/pages", "/embed/queries", "/embed/query_image"}
