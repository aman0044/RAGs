"""How the colpali service resolves its weights.

`vidore/colpali-v1.3` is a LoRA adapter, not a full model, so "point the service
at a local path" means *two* paths -- and getting that wrong is the difference
between loading from disk and silently reaching for the HF cache. These tests
pin the dispatch without loading 5.9 GB: the two loaders are stubbed and only
the decision, the arguments and the failure message are asserted.
"""

from __future__ import annotations

import os
import pathlib

import pytest

from docrag.colpali.model import ColPaliEmbedder, _require_dir
from docrag.core.config import Settings


@pytest.fixture
def exported(tmp_path):
    """A directory shaped like scripts/export_colpali_weights.py output."""
    (tmp_path / "adapter").mkdir()
    (tmp_path / "base").mkdir()
    return tmp_path


@pytest.fixture(autouse=True)
def _isolate_env(monkeypatch):
    """Keep these assertions about the code's defaults, not this machine's.

    `Settings` reads `.env` and DOCRAG_* env vars, so without this a developer's
    local config silently decides whether a default test passes.
    """
    for name in list(os.environ):
        if name.startswith("DOCRAG_"):
            monkeypatch.delenv(name, raising=False)


def settings(**overrides) -> Settings:
    """Settings with the env file ignored, so only explicit overrides apply."""
    return Settings(
        _env_file=None, api_key="x", torch_device="cpu", allow_cpu_fallback=True, **overrides
    )


# -- the default is unchanged -------------------------------------------------
def test_the_defaults_name_the_exported_leaf_directories():
    """Local-first by default, and the paths must be the leaf dirs.

    Pointing either at the shared parent (`models/colpali-v1.3`) fails at load:
    the parent holds no config.json and no adapter_config.json.
    """
    config = settings()
    assert config.colpali_model_name == "vidore/colpali-v1.3"
    assert config.colpali_adapter == "./models/colpali-v1.3/adapter"
    assert config.colpali_base_model == "./models/colpali-v1.3/base"
    assert config.colpali_adapter_source == "./models/colpali-v1.3/adapter"
    assert config.colpali_is_local is True


def test_the_defaults_are_relative_so_the_container_must_override_them():
    """A relative default only resolves from the repo root.

    The container's workdir is /app and the mount is at /models, so
    docker/compose.yaml sets both explicitly -- this test exists so that
    coupling is visible rather than folklore.
    """
    compose = pathlib.Path("docker/compose.yaml").read_text()
    assert "DOCRAG_COLPALI_ADAPTER: /models/colpali-v1.3/adapter" in compose
    assert "DOCRAG_COLPALI_BASE_MODEL: /models/colpali-v1.3/base" in compose


def test_clearing_the_paths_falls_back_to_the_repo_id():
    """The HF-cache path must remain reachable, for a host with no export."""
    config = settings(colpali_adapter=None, colpali_base_model=None)
    assert config.colpali_adapter_source == "vidore/colpali-v1.3"
    assert config.colpali_is_local is False


def test_without_a_base_path_it_loads_by_name(monkeypatch, exported):
    """One from_pretrained on the adapter, letting transformers find the base."""
    calls = []

    def record(self, colpali, name, device):
        calls.append(("name", name, device))
        return _FakeModel()

    monkeypatch.setattr(ColPaliEmbedder, "_load_by_name", record)
    monkeypatch.setattr(ColPaliEmbedder, "_load_from_paths", lambda *a: pytest.fail("used paths"))
    _stub_deps(monkeypatch)

    ColPaliEmbedder(settings(colpali_adapter=None, colpali_base_model=None)).load()
    assert calls == [("name", "vidore/colpali-v1.3", "cpu")]


# -- explicit paths -----------------------------------------------------------
def test_a_base_path_switches_to_the_two_step_load(monkeypatch, exported):
    """Both paths are passed through, adapter and base kept distinct."""
    calls = []

    def record(self, colpali, base, adapter, device):
        calls.append((base, adapter, device))
        return _FakeModel()

    monkeypatch.setattr(ColPaliEmbedder, "_load_from_paths", record)
    monkeypatch.setattr(ColPaliEmbedder, "_load_by_name", lambda *a: pytest.fail("used repo id"))
    _stub_deps(monkeypatch)

    ColPaliEmbedder(
        settings(
            colpali_adapter=str(exported / "adapter"),
            colpali_base_model=str(exported / "base"),
        )
    ).load()

    assert calls == [(str(exported / "base"), str(exported / "adapter"), "cpu")]


def test_the_processor_comes_from_the_adapter_not_the_base(monkeypatch, exported):
    """The base repo ships weights only; tokenizer and preprocessor_config are
    with the adapter, so loading the processor from the base would 404."""
    seen = []
    monkeypatch.setattr(ColPaliEmbedder, "_load_from_paths", lambda *a: _FakeModel())
    _stub_deps(monkeypatch, processor_spy=seen)

    ColPaliEmbedder(
        settings(
            colpali_adapter=str(exported / "adapter"),
            colpali_base_model=str(exported / "base"),
        )
    ).load()

    assert seen == [str(exported / "adapter")]


# -- failing before the load, not during it -----------------------------------
@pytest.mark.parametrize("missing", ["adapter", "base"])
def test_a_missing_directory_fails_with_instructions(monkeypatch, exported, missing):
    """A typo must not surface as an opaque error 60 seconds into a 6 GB load."""
    (exported / missing).rmdir()
    monkeypatch.setattr(
        ColPaliEmbedder, "_load_from_paths", lambda *a: pytest.fail("loaded anyway")
    )
    _stub_deps(monkeypatch)

    with pytest.raises(FileNotFoundError) as exc:
        ColPaliEmbedder(
            settings(
                colpali_adapter=str(exported / "adapter"),
                colpali_base_model=str(exported / "base"),
            )
        ).load()

    message = str(exc.value)
    assert "export_colpali_weights.py" in message, "the error must say how to fix it"
    assert missing in message


def test_require_dir_names_the_setting_not_just_the_path(tmp_path):
    """The reader needs to know which env var to change."""
    with pytest.raises(FileNotFoundError, match="DOCRAG_COLPALI_BASE_MODEL"):
        _require_dir(str(tmp_path / "nope"), "DOCRAG_COLPALI_BASE_MODEL")


def test_require_dir_accepts_a_real_directory(tmp_path):
    assert _require_dir(str(tmp_path), "DOCRAG_COLPALI_ADAPTER") is None


# -- the three settings are genuinely separate --------------------------------
def test_the_model_name_is_identity_not_a_load_source(monkeypatch, exported):
    """Health reports the name; the weights come from the two paths.

    Otherwise `/healthz` would answer with a container-local directory, which
    tells a caller nothing about which model is serving.
    """
    monkeypatch.setattr(ColPaliEmbedder, "_load_from_paths", lambda *a: _FakeModel())
    _stub_deps(monkeypatch)

    embedder = ColPaliEmbedder(
        settings(
            colpali_model_name="vidore/colpali-v1.3",
            colpali_adapter=str(exported / "adapter"),
            colpali_base_model=str(exported / "base"),
        )
    )
    embedder.load()
    assert embedder.health().model == "vidore/colpali-v1.3"


def test_an_adapter_path_without_a_base_still_uses_the_cache(monkeypatch, exported, caplog):
    """Half-configured is easy to do by accident and looks like it worked.

    The adapter loads from disk but the base is still resolved by repo id, so
    the HF cache is not actually out of the picture -- and the log has to say so.
    """
    calls = []

    def record(self, colpali, name, device):
        calls.append(name)
        return _FakeModel()

    monkeypatch.setattr(ColPaliEmbedder, "_load_by_name", record)
    monkeypatch.setattr(ColPaliEmbedder, "_load_from_paths", lambda *a: pytest.fail("went local"))
    _stub_deps(monkeypatch)

    with caplog.at_level("WARNING"):
        ColPaliEmbedder(
            settings(colpali_adapter=str(exported / "adapter"), colpali_base_model=None)
        ).load()

    assert calls == [str(exported / "adapter")], "the adapter path must still be honoured"
    assert "DOCRAG_COLPALI_BASE_MODEL is not" in caplog.text


def test_only_both_paths_together_count_as_local(exported):
    assert not settings(
        colpali_adapter=str(exported / "adapter"), colpali_base_model=None
    ).colpali_is_local
    assert not settings(
        colpali_adapter=None, colpali_base_model=str(exported / "base")
    ).colpali_is_local
    assert settings(
        colpali_adapter=str(exported / "adapter"),
        colpali_base_model=str(exported / "base"),
    ).colpali_is_local


def test_the_old_env_var_name_still_sets_the_model_name(monkeypatch):
    """DOCRAG_COLPALI_MODEL predates the split; an existing .env must not break."""
    monkeypatch.setenv("DOCRAG_COLPALI_MODEL", "vidore/colpali-v1.2")
    monkeypatch.setenv("DOCRAG_API_KEY", "x")
    assert Settings(_env_file=None).colpali_model_name == "vidore/colpali-v1.2"


def test_the_new_env_var_wins_over_the_old_one(monkeypatch):
    monkeypatch.setenv("DOCRAG_COLPALI_MODEL", "old")
    monkeypatch.setenv("DOCRAG_COLPALI_MODEL_NAME", "new")
    monkeypatch.setenv("DOCRAG_API_KEY", "x")
    assert Settings(_env_file=None).colpali_model_name == "new"


# -- helpers ------------------------------------------------------------------
class _FakeModel:
    """Stands in for a loaded ColPali: just enough for load()'s device check."""

    def eval(self):
        return self

    def parameters(self):
        import torch

        yield torch.zeros(1)


def _stub_deps(monkeypatch, processor_spy: list | None = None):
    """Neutralise the two heavy imports inside load(), keeping the dispatch real."""
    import colpali_engine.models as models

    class FakeProcessor:
        @classmethod
        def from_pretrained(cls, source, *args, **kwargs):
            if processor_spy is not None:
                processor_spy.append(source)
            return cls()

    monkeypatch.setattr(models, "ColPaliProcessor", FakeProcessor)
