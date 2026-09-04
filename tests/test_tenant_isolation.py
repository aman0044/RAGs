"""Multi-tenancy is the security boundary of this service.

One collection holds every tenant's pages, so a missing filter is not a bug that
returns too many rows -- it is a cross-tenant data leak. These tests assert the
property four ways:

* structurally -- nothing outside `vectorstore/repo.py` may hold a Qdrant client;
* by process -- importing retrieval or ingestion must not even load
  `qdrant_client`, which is the guarantee the service split buys over the
  previous shared-library arrangement;
* by contract -- no wire schema anywhere declares a `user_id`, so no handler can
  be written that takes its tenant from a request body;
* behaviourally -- every filter the repository builds carries the tenant term.
"""

from __future__ import annotations

import ast
import re
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from qdrant_client import models

from docrag.core.config import Settings
from docrag.core.tenancy import TenantContext
from docrag.vectorstore.repo import PageVectors, QdrantRepo

SRC = Path(__file__).resolve().parents[1] / "src" / "docrag"

# Holding a client is what makes an unfiltered query possible, so that is what is
# forbidden -- not the method names, which `repo.count(...)` legitimately shares.
# `from qdrant_client import models` stays allowed: those are type definitions.
CLIENT_CONSTRUCTION = re.compile(r"\b(Async)?QdrantClient\b")
# Every point-touching method, called on anything that looks like a raw client.
CLIENT_CALL = re.compile(
    r"\b\w*client\.(query_points|query_points_groups|query_batch_points|scroll|retrieve"
    r"|search|search_batch|upsert|upload_points|upload_collection|delete|count"
    r"|set_payload|overwrite_payload|delete_payload)\s*\(",
    re.IGNORECASE,
)

# The one file allowed to touch Qdrant, and the only place a raw client exists.
REPO_FILE = Path("vectorstore/repo.py")

# Where a TenantContext may legitimately be built. See core/tenancy.py for why
# each is safe; anything else is a tenant taken from an untrusted input.
TENANT_CONSTRUCTION_ALLOWED = {
    Path("core/tenancy.py"),  # the definition itself
    Path("retrieval/deps.py"),  # public edge: authenticated principal
    Path("ingestion/deps.py"),  # public edge: authenticated principal
    Path("vectorstore/deps.py"),  # internal: relayed via X-Tenant-Id
    Path("ingestion/worker/tasks.py"),  # internal: relayed via the arq payload
}


def _source_files() -> list[Path]:
    """Every source file the guards scan. Sorted, so failures list stably."""
    return sorted(path for path in SRC.rglob("*.py") if "__pycache__" not in path.parts)


def _code_lines(path: Path):
    """Yield (lineno, line), skipping whole-line comments.

    Comments are skipped so a guard cannot be tripped by the prose explaining
    it -- docstrings still get through, which is why the schema guard parses.
    """
    for lineno, line in enumerate(path.read_text().splitlines(), start=1):
        if line.lstrip().startswith("#"):
            continue
        yield lineno, line


# -- structural: only the repository holds a client ---------------------------
def test_only_the_repository_talks_to_qdrant():
    """A tenant filter a route can forget to apply is not a boundary."""
    offenders: list[str] = []
    for path in _source_files():
        relative = path.relative_to(SRC)
        if relative == REPO_FILE:
            continue
        for lineno, line in _code_lines(path):
            if CLIENT_CONSTRUCTION.search(line) or CLIENT_CALL.search(line):
                offenders.append(f"{relative}:{lineno}: {line.strip()}")

    assert not offenders, (
        f"Qdrant client access outside {REPO_FILE}:\n  "
        + "\n  ".join(offenders)
        + "\nRoute it through the vectorstore service so the tenant filter cannot be omitted."
    )


def test_the_repository_is_where_we_think_it_is():
    """A guard that skips a file that has been renamed away guards nothing."""
    assert (SRC / REPO_FILE).is_file()


@pytest.mark.parametrize(
    "line",
    [
        "    client = QdrantClient(url='http://qdrant:6333')",
        "    hits = self._client.query_points(collection_name='x', query=q)",
        "    rows, _ = qdrant_client.scroll(collection_name='x')",
        "    await async_client.upsert(collection_name='x', points=pts)",
    ],
)
def test_the_guard_actually_catches_violations(line):
    """A guard that cannot fail is not a guard."""
    assert CLIENT_CONSTRUCTION.search(line) or CLIENT_CALL.search(line)


@pytest.mark.parametrize(
    "line",
    [
        "from qdrant_client import models",
        "    already_indexed = await store.count(tenant, doc_id=doc_id) > 0",
        "@router.delete('/{doc_id}')",
        "    points = await store.search(tenant, query_full=q, top_k=3)",
    ],
)
def test_the_guard_does_not_flag_legitimate_code(line):
    assert not (CLIENT_CONSTRUCTION.search(line) or CLIENT_CALL.search(line))


# -- by process: the split is real, not just tidy imports ---------------------
@pytest.mark.parametrize(
    ("module", "forbidden"),
    [
        ("docrag.retrieval.main", "qdrant_client"),
        ("docrag.ingestion.main", "qdrant_client"),
        ("docrag.ingestion.worker.settings", "qdrant_client"),
        # And the mirror-image property: no CPU service loads the model.
        ("docrag.retrieval.main", "torch"),
        ("docrag.ingestion.main", "torch"),
        ("docrag.ingestion.worker.settings", "torch"),
    ],
)
def test_public_services_do_not_even_load_the_forbidden_dependency(module, forbidden):
    """Importing the app must not drag in what the split exists to keep out.

    This is what the service boundary buys over the old arrangement, where the
    repository was a library and both API processes held a live client.
    """
    probe = (
        "import importlib, sys;"
        f"importlib.import_module({module!r});"
        f"sys.exit(1 if {forbidden!r} in sys.modules else 0)"
    )
    result = subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True)
    assert result.returncode == 0, (
        f"{module} pulled in {forbidden!r}.\n{result.stdout}{result.stderr}"
    )


# -- by contract: the tenant is never a body field ----------------------------
def _pydantic_fields(path: Path) -> list[tuple[str, str, int]]:
    """(class name, field name, line) for every pydantic model in a file.

    Parsed rather than grepped: a docstring that *mentions* user_id is fine, a
    field that declares it is not, and only the AST can tell those apart.
    """
    tree = ast.parse(path.read_text())
    found = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.ClassDef):
            continue
        bases = {ast.unparse(base) for base in node.bases}
        if not bases & {"BaseModel", "pydantic.BaseModel"}:
            continue
        for item in node.body:
            if isinstance(item, ast.AnnAssign) and isinstance(item.target, ast.Name):
                found.append((node.name, item.target.id, item.lineno))
    return found


def test_no_wire_schema_declares_a_user_id():
    """The tenant travels in a header, so no request model may offer the field.

    If a schema could carry `user_id`, a handler could read it -- and a tenant a
    caller can name is not a tenant at all.
    """
    offenders = [
        f"{path.relative_to(SRC)}:{lineno}: {class_name}.{field}"
        for path in _source_files()
        for class_name, field, lineno in _pydantic_fields(path)
        if field in {"user_id", "tenant", "tenant_id"}
    ]
    assert not offenders, (
        "a pydantic model declares a tenant field:\n  "
        + "\n  ".join(offenders)
        + "\nThe tenant belongs in the X-Tenant-Id header, not in a payload."
    )


def test_the_schema_guard_reads_real_models():
    """It must actually be finding fields, or it passes by looking at nothing."""
    fields = {field for _cls, field, _line in _pydantic_fields(SRC / "vectorstore" / "schemas.py")}
    assert {"doc_id", "top_k", "pages"} <= fields


def test_tenant_contexts_are_built_only_at_authenticated_boundaries():
    offenders = [
        f"{path.relative_to(SRC)}:{lineno}: {line.strip()}"
        for path in _source_files()
        if path.relative_to(SRC) not in TENANT_CONSTRUCTION_ALLOWED
        for lineno, line in _code_lines(path)
        if "TenantContext(" in line
    ]
    assert not offenders, (
        "a TenantContext is built outside an authenticated boundary:\n  "
        + "\n  ".join(offenders)
        + "\nSee core/tenancy.py for the four places this is permitted, and why."
    )


def test_every_allowed_tenant_construction_site_still_exists():
    """Otherwise the allowlist silently becomes a list of stale paths."""
    for relative in TENANT_CONSTRUCTION_ALLOWED:
        assert (SRC / relative).is_file(), f"{relative} is on the allowlist but does not exist"


# -- behavioural: every filter carries the tenant -----------------------------
class RecordingClient:
    """Captures every filter the repository sends."""

    def __init__(self) -> None:
        """Start with nothing captured."""
        self.filters: list[models.Filter] = []
        self.upserted: list[models.PointStruct] = []

    def collection_exists(self, collection_name):  # noqa: ARG002
        """The collection always exists, so `ensure_collection` skips creation."""
        return True

    def create_collection(self, **kwargs):
        """Accepted and ignored."""
        return None

    def create_payload_index(self, **kwargs):
        """Accepted and ignored."""
        return None

    def get_collection(self, collection_name):  # noqa: ARG002
        """Healthy, so `healthy()` returns True."""
        return SimpleNamespace(status="green")

    def close(self):
        """Nothing to close."""
        return None

    def upsert(self, *, collection_name, points, wait=True):  # noqa: ARG002
        """Keep the points so their ids and payloads can be asserted."""
        self.upserted.extend(points)

    def query_points(self, **kwargs):
        """Capture the rerank filter *and* every prefetch branch's filter."""
        self._capture(kwargs.get("query_filter"))
        for prefetch in kwargs.get("prefetch") or []:
            self._capture(prefetch.filter)
        return SimpleNamespace(points=[])

    def scroll(self, **kwargs):
        """Capture the scroll filter and return an empty page."""
        self._capture(kwargs.get("scroll_filter"))
        return [], None

    def count(self, **kwargs):
        """Capture the count filter and return zero."""
        self._capture(kwargs.get("count_filter"))
        return SimpleNamespace(count=0)

    def delete(self, **kwargs):
        """Capture the filter out of the points selector."""
        selector = kwargs.get("points_selector")
        self._capture(getattr(selector, "filter", None))

    def _capture(self, value):
        """Record a filter, failing immediately if the call had none at all."""
        assert value is not None, "a Qdrant call was made with no filter at all"
        self.filters.append(value)


@pytest.fixture
def repo_and_client() -> tuple[QdrantRepo, RecordingClient]:
    """A real repository over a fake client, so filters can be inspected."""
    client = RecordingClient()
    return QdrantRepo(client, Settings(api_key="test")), client


def _tenants_named(filters: list[models.Filter]) -> list[str]:
    """Every user_id named across the captured filters.

    Asserts as it goes that each filter has a tenant term at all, so a filter
    built without one fails here rather than yielding an empty list.
    """
    names = []
    for filter_ in filters:
        matched = [
            condition.match.value
            for condition in filter_.must
            if isinstance(condition, models.FieldCondition) and condition.key == "user_id"
        ]
        assert matched, f"filter without a user_id term: {filter_}"
        names.extend(matched)
    return names


def test_every_read_and_write_path_is_tenant_filtered(repo_and_client):
    repo, client = repo_and_client
    alice = TenantContext(user_id="alice")

    repo.search(alice, query_full=[[0.0] * 128], top_k=3)
    repo.search(alice, query_full=[[0.0] * 128], query_prefetch=[[0.0] * 128], top_k=3)
    repo.list_documents(alice, limit=10)
    repo.get_page_payload(alice, "doc1", 1)
    repo.count(alice)
    repo.count(alice, doc_id="doc1")
    repo.delete_document(alice, "doc1")
    repo.delete_tenant(alice)

    assert client.filters, "no filters captured -- the test drove nothing"
    assert set(_tenants_named(client.filters)) == {"alice"}


def test_prefetch_branches_are_filtered_too(repo_and_client):
    """The pooled prefetch runs before the rerank; an unfiltered branch would
    select another tenant's candidates even though the final stage is filtered."""
    repo, client = repo_and_client
    repo.search(TenantContext(user_id="bob"), query_full=[[0.0] * 128], top_k=3)

    # one rerank filter + one per pooled branch
    assert len(client.filters) == 3
    assert set(_tenants_named(client.filters)) == {"bob"}


def test_extra_conditions_never_displace_the_tenant_term(repo_and_client):
    repo, client = repo_and_client
    repo.search(
        TenantContext(user_id="alice"),
        query_full=[[0.0] * 128],
        top_k=3,
        label="policy",
        doc_id="doc1",
    )
    for filter_ in client.filters:
        keys = [c.key for c in filter_.must if isinstance(c, models.FieldCondition)]
        assert keys[0] == "user_id"
        assert {"label", "doc_id"} <= set(keys)


def test_upserted_points_carry_the_tenant_in_payload_and_id(repo_and_client):
    repo, client = repo_and_client
    vectors = PageVectors(
        page=1,
        full=[[0.0] * 128],
        pooled_rows=[[0.0] * 128],
        pooled_cols=[[0.0] * 128],
        image_path="pages/alice/doc1/0001.webp",
    )
    repo.upsert_pages(
        TenantContext(user_id="alice"),
        doc_id="doc1",
        doc_name="policy.pdf",
        label="policy",
        page_count=1,
        pages=[vectors],
    )
    repo.upsert_pages(
        TenantContext(user_id="bob"),
        doc_id="doc1",  # same file, different tenant
        doc_name="policy.pdf",
        label="policy",
        page_count=1,
        pages=[vectors],
    )

    assert [point.payload["user_id"] for point in client.upserted] == ["alice", "bob"]
    # Identical content from two tenants must not overwrite one another.
    assert client.upserted[0].id != client.upserted[1].id


def test_reingest_is_idempotent(repo_and_client):
    repo, client = repo_and_client
    vectors = PageVectors(
        page=1,
        full=[[0.0] * 128],
        pooled_rows=[[0.0] * 128],
        pooled_cols=[[0.0] * 128],
        image_path="pages/alice/doc1/0001.webp",
    )
    for _ in range(2):
        repo.upsert_pages(
            TenantContext(user_id="alice"),
            doc_id="doc1",
            doc_name="policy.pdf",
            label=None,
            page_count=1,
            pages=[vectors],
        )
    assert client.upserted[0].id == client.upserted[1].id
