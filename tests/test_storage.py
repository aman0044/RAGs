"""Page/PDF persistence -- the thing the notebook had no answer for."""

from __future__ import annotations

import pytest
from PIL import Image

from docrag.core.config import Settings
from docrag.core.storage import LocalStorage


@pytest.fixture
def storage(tmp_path) -> LocalStorage:
    """Storage rooted in tmp_path, so each test gets its own volume."""
    return LocalStorage(Settings(storage_root=tmp_path, api_key="test"))


def test_pdf_roundtrip(storage):
    storage.put_pdf("alice", "doc1", b"%PDF-1.4 fake")
    assert storage.get_pdf("alice", "doc1") == b"%PDF-1.4 fake"


def test_page_is_written_and_payload_path_is_relative(storage):
    path = storage.put_page("alice", "doc1", 1, Image.new("RGB", (32, 32), "white"))

    # The payload must not embed the container's absolute mount point, or the
    # records break the moment the volume moves.
    assert path == "pages/alice/doc1/0001.webp"
    assert storage.page_path("alice", "doc1", 1) is not None


def test_pages_are_zero_padded_so_they_sort(storage):
    for page in (1, 2, 10):
        storage.put_page("alice", "doc1", page, Image.new("RGB", (8, 8)))
    names = sorted(p.name for p in storage.page_path("alice", "doc1", 1).parent.iterdir())
    assert names == ["0001.webp", "0002.webp", "0010.webp"]


def test_missing_page_returns_none_rather_than_raising(storage):
    assert storage.page_path("alice", "doc1", 99) is None


@pytest.mark.parametrize("user_id", ["../../etc", "a/b", ""])
def test_path_traversal_in_user_id_is_rejected(storage, user_id):
    # user_id arrives from a header; without this it is an arbitrary-write bug.
    with pytest.raises(ValueError):
        storage.put_pdf(user_id, "doc1", b"x")


@pytest.mark.parametrize("doc_id", ["../../../etc/passwd", "a/b"])
def test_path_traversal_in_doc_id_is_rejected(storage, doc_id):
    with pytest.raises(ValueError):
        storage.page_path("alice", doc_id, 1)


def test_delete_removes_pages_and_pdf(storage):
    storage.put_pdf("alice", "doc1", b"%PDF")
    storage.put_page("alice", "doc1", 1, Image.new("RGB", (8, 8)))

    storage.delete_document("alice", "doc1")

    assert storage.page_path("alice", "doc1", 1) is None
    with pytest.raises(FileNotFoundError):
        storage.get_pdf("alice", "doc1")


def test_delete_is_safe_when_nothing_exists(storage):
    storage.delete_document("alice", "nothinghere")  # must not raise


def test_tenants_do_not_share_directories(storage, tmp_path):
    storage.put_page("alice", "doc1", 1, Image.new("RGB", (8, 8)))
    storage.put_page("bob", "doc1", 1, Image.new("RGB", (8, 8)))

    assert (tmp_path / "pages" / "alice" / "doc1" / "0001.webp").exists()
    assert (tmp_path / "pages" / "bob" / "doc1" / "0001.webp").exists()
