"""End-to-end against a real Qdrant engine (embedded `:memory:` mode).

The fake-client tests prove the repository *builds* the right filters; these
prove Qdrant *accepts* the collection schema and the two-stage prefetch query.
Those are the parts most likely to break silently on a client or server upgrade.

No network, no GPU: vectors are synthetic but the shapes and the query plan are
the real ones.

Caveat: local mode warns that payload indexes have no effect, so these tests
verify that filtering is *correct*, not that `is_tenant` segment grouping makes
it *fast*. That optimisation only engages against a real server.
"""

from __future__ import annotations

import numpy as np
import pytest
from qdrant_client import QdrantClient

from docrag.core.config import IMAGE_SEQ_LEN, PATCH_GRID, Settings
from docrag.vectorstore.repo import PageVectors, QdrantRepo
from docrag.core.tenancy import TenantContext

N_PROMPT_TOKENS = 7
FULL_ROWS = IMAGE_SEQ_LEN + N_PROMPT_TOKENS  # 1031
POOLED_ROWS = PATCH_GRID + N_PROMPT_TOKENS  # 39

ALICE = TenantContext(user_id="alice")
BOB = TenantContext(user_id="bob")


def unit_rows(count: int, seed: int, dim: int = 128) -> list[list[float]]:
    """`count` unit-norm rows from a fixed seed.

    Unit-norm because the comparator is cosine and MaxSim assumes it; the seed
    makes "which page scored highest" reproducible.
    """
    rng = np.random.default_rng(seed)
    array = rng.normal(size=(count, dim))
    array /= np.linalg.norm(array, axis=1, keepdims=True)
    return array.astype(np.float32).tolist()


def page_vectors(seed: int, page: int = 1) -> PageVectors:
    """One page's three vectors at the real 1031/39-row shapes."""
    return PageVectors(
        page=page,
        full=unit_rows(FULL_ROWS, seed),
        pooled_rows=unit_rows(POOLED_ROWS, seed + 1000),
        pooled_cols=unit_rows(POOLED_ROWS, seed + 2000),
        image_path=f"pages/x/y/{page:04d}.webp",
    )


@pytest.fixture
def repo() -> QdrantRepo:
    """A repository over an embedded `:memory:` Qdrant -- a real engine, no server."""
    # Local mode runs the same query planner in-process; no server needed.
    repo = QdrantRepo(QdrantClient(":memory:"), Settings(api_key="test"))
    repo.ensure_collection()
    return repo


def test_the_collection_schema_is_accepted_by_qdrant(repo):
    """float16 + on_disk + m=0 + MAX_SIM multivector, three named vectors."""
    info = repo._client.get_collection("docrag_pages")
    vectors = info.config.params.vectors
    assert set(vectors) == {"colpali_full", "pooled_rows", "pooled_cols"}
    assert vectors["colpali_full"].multivector_config.comparator == "max_sim"
    assert vectors["colpali_full"].size == 128


def test_ensure_collection_is_idempotent(repo):
    repo.ensure_collection()
    repo.ensure_collection()
    assert repo.healthy()


def test_upsert_then_search_returns_the_page(repo):
    vectors = page_vectors(seed=1)
    repo.upsert_pages(
        ALICE, doc_id="doc1", doc_name="policy.pdf", label="policy", page_count=1, pages=[vectors]
    )
    assert repo.count(ALICE) == 1

    # Query with the stored vector itself: it must rank first.
    hits = repo.search(ALICE, query_full=vectors.full, top_k=3)
    assert len(hits) == 1
    assert hits[0].payload["doc_id"] == "doc1"
    assert hits[0].payload["user_id"] == "alice"
    assert hits[0].payload["image_path"] == "pages/x/y/0001.webp"


def test_search_never_crosses_tenants(repo):
    """The property the whole single-collection design rests on."""
    alice_page = page_vectors(seed=1)
    bob_page = page_vectors(seed=2)
    repo.upsert_pages(
        ALICE, doc_id="a", doc_name="a.pdf", label=None, page_count=1, pages=[alice_page]
    )
    repo.upsert_pages(BOB, doc_id="b", doc_name="b.pdf", label=None, page_count=1, pages=[bob_page])

    # Query with *bob's* vector while authenticated as alice: the best possible
    # match is bob's page, so an unfiltered search would certainly return it.
    hits = repo.search(ALICE, query_full=bob_page.full, top_k=10)

    assert {hit.payload["user_id"] for hit in hits} == {"alice"}
    assert repo.count(ALICE) == 1
    assert repo.count(BOB) == 1


def test_reingest_overwrites_instead_of_duplicating(repo):
    for _ in range(3):
        repo.upsert_pages(
            ALICE,
            doc_id="doc1",
            doc_name="policy.pdf",
            label="policy",
            page_count=1,
            pages=[page_vectors(seed=1)],
        )
    assert repo.count(ALICE, doc_id="doc1") == 1


def test_prefetch_and_single_stage_agree_on_a_small_corpus(repo):
    """Prefetch fidelity: with fewer points than prefetch_k, the pooled tier must
    not change the ranking at all."""
    pages = {f"doc{i}": page_vectors(seed=i) for i in range(10)}
    for doc_id, vectors in pages.items():
        repo.upsert_pages(
            ALICE,
            doc_id=doc_id,
            doc_name=f"{doc_id}.pdf",
            label=None,
            page_count=1,
            pages=[vectors],
        )

    query = pages["doc4"].full
    with_prefetch = [h.payload["doc_id"] for h in repo.search(ALICE, query_full=query, top_k=5)]

    repo._settings.enable_prefetch = False
    single_stage = [h.payload["doc_id"] for h in repo.search(ALICE, query_full=query, top_k=5)]

    assert with_prefetch[0] == "doc4"
    assert with_prefetch == single_stage


def test_label_filter_narrows_within_the_tenant(repo):
    repo.upsert_pages(
        ALICE, doc_id="p", doc_name="p.pdf", label="policy", page_count=1, pages=[page_vectors(1)]
    )
    repo.upsert_pages(
        ALICE, doc_id="c", doc_name="c.pdf", label="claim", page_count=1, pages=[page_vectors(2)]
    )

    hits = repo.search(ALICE, query_full=page_vectors(2).full, top_k=10, label="policy")
    assert [hit.payload["doc_id"] for hit in hits] == ["p"]


def test_multi_page_documents_list_once(repo):
    repo.upsert_pages(
        ALICE,
        doc_id="doc1",
        doc_name="long.pdf",
        label=None,
        page_count=3,
        pages=[page_vectors(seed=i, page=i) for i in (1, 2, 3)],
    )
    assert repo.count(ALICE) == 3

    # list_documents scrolls page 1 only, which is how one row per document is
    # produced without a DISTINCT.
    documents, _ = repo.list_documents(ALICE, limit=10)
    assert [doc["doc_id"] for doc in documents] == ["doc1"]
    assert documents[0]["page_count"] == 3


def test_delete_document_removes_every_page(repo):
    repo.upsert_pages(
        ALICE,
        doc_id="doc1",
        doc_name="long.pdf",
        label=None,
        page_count=2,
        pages=[page_vectors(seed=i, page=i) for i in (1, 2)],
    )
    repo.delete_document(ALICE, "doc1")
    assert repo.count(ALICE) == 0


def test_delete_tenant_leaves_other_tenants_intact(repo):
    repo.upsert_pages(
        ALICE, doc_id="a", doc_name="a", label=None, page_count=1, pages=[page_vectors(1)]
    )
    repo.upsert_pages(
        BOB, doc_id="b", doc_name="b", label=None, page_count=1, pages=[page_vectors(2)]
    )

    repo.delete_tenant(ALICE)

    assert repo.count(ALICE) == 0
    assert repo.count(BOB) == 1


def test_get_page_payload_is_tenant_scoped(repo):
    repo.upsert_pages(
        BOB, doc_id="b", doc_name="b.pdf", label=None, page_count=1, pages=[page_vectors(2)]
    )
    assert repo.get_page_payload(BOB, "b", 1) is not None
    # Same doc_id, wrong tenant: must be indistinguishable from missing.
    assert repo.get_page_payload(ALICE, "b", 1) is None
