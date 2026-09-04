"""The GPU memory ceiling on the colpali service.

Docker has no cgroup for VRAM -- `deploy.resources.limits` cannot express it --
so the cap lives in the process, applied through
`torch.cuda.set_per_process_memory_fraction`. That takes a *fraction of total
device memory*, so the interesting logic is the conversion from an absolute GiB
figure, and these tests pin it without needing a GPU.
"""

from __future__ import annotations

import os
import pathlib
from types import SimpleNamespace

import pytest

from docrag.colpali.model import ColPaliEmbedder
from docrag.core.config import Settings

GIB = 1024**3


@pytest.fixture(autouse=True)
def _isolate_env(monkeypatch):
    """Assert on the code's defaults, not on this machine's .env."""
    for name in list(os.environ):
        if name.startswith("DOCRAG_"):
            monkeypatch.delenv(name, raising=False)


def settings(**overrides) -> Settings:
    return Settings(_env_file=None, api_key="x", **overrides)


class FakeCuda:
    """Records what would have been asked of torch.cuda."""

    def __init__(self, total_gib: float) -> None:
        self.total = total_gib * GIB
        self.calls: list[tuple[float, int]] = []

    def get_device_properties(self, device):
        return SimpleNamespace(total_memory=self.total)

    def set_per_process_memory_fraction(self, fraction, index):
        self.calls.append((fraction, index))


@pytest.fixture
def cuda(monkeypatch):
    """A 121 GiB device, matching the GB10 this project runs on."""
    fake = FakeCuda(121.69)
    monkeypatch.setattr("docrag.colpali.model.torch.cuda", fake)
    return fake


def apply(cuda_stub, **overrides) -> None:
    ColPaliEmbedder(settings(**overrides))._apply_gpu_memory_limit()


# -- the default is the requested 16 GiB --------------------------------------
def test_the_default_cap_is_16_gib():
    assert settings().gpu_memory_limit_gib == 16.0


def test_compose_sets_the_cap_explicitly():
    """On a shared GPU this is the first number an operator reaches for, so it
    should be visible in compose rather than buried in a config default."""
    compose = pathlib.Path("docker/compose.yaml").read_text()
    assert 'DOCRAG_GPU_MEMORY_LIMIT_GIB: "16"' in compose


# -- absolute GiB -> fraction --------------------------------------------------
def test_the_limit_is_converted_to_a_fraction_of_total_memory(cuda):
    apply(cuda, gpu_memory_limit_gib=16.0, torch_device="cuda:0")
    assert len(cuda.calls) == 1
    fraction, index = cuda.calls[0]
    assert fraction == pytest.approx(16.0 * GIB / cuda.total)
    # 16 of 121.69 GiB
    assert fraction == pytest.approx(0.13149, abs=1e-4)
    assert index == 0


def test_the_same_setting_gives_the_same_ceiling_on_a_smaller_gpu(monkeypatch):
    """The point of storing GiB rather than a fraction: 16 GiB stays 16 GiB."""
    small = FakeCuda(24.0)
    monkeypatch.setattr("docrag.colpali.model.torch.cuda", small)
    apply(small, gpu_memory_limit_gib=16.0, torch_device="cuda:0")
    fraction, _ = small.calls[0]
    assert fraction * small.total == pytest.approx(16.0 * GIB)


def test_the_device_index_is_honoured(cuda):
    apply(cuda, gpu_memory_limit_gib=16.0, torch_device="cuda:1")
    assert cuda.calls[0][1] == 1


def test_a_bare_cuda_device_maps_to_index_zero(cuda):
    """torch.device("cuda").index is None; the API needs an int."""
    apply(cuda, gpu_memory_limit_gib=16.0, torch_device="cuda")
    assert cuda.calls[0][1] == 0


# -- the cases where capping is skipped ----------------------------------------
def test_no_cap_is_applied_when_the_limit_is_none(cuda):
    apply(cuda, gpu_memory_limit_gib=None, torch_device="cuda:0")
    assert cuda.calls == []


def test_nothing_is_capped_on_cpu(cuda):
    """A CPU run has no device memory to bound, and the call would raise."""
    apply(cuda, gpu_memory_limit_gib=16.0, torch_device="cpu", allow_cpu_fallback=True)
    assert cuda.calls == []


def test_a_limit_at_or_above_the_device_size_is_skipped(cuda, caplog):
    """A fraction >= 1.0 buys nothing; say so instead of pretending to cap."""
    with caplog.at_level("WARNING"):
        apply(cuda, gpu_memory_limit_gib=200.0, torch_device="cuda:0")
    assert cuda.calls == []
    assert "not capping" in caplog.text


def test_the_cap_is_logged_before_the_weights_load(cuda, caplog):
    """An OOM traceback on a 121 GiB card is baffling unless the cap that caused
    it is right above it in the log."""
    with caplog.at_level("INFO"):
        apply(cuda, gpu_memory_limit_gib=16.0, torch_device="cuda:0")
    assert "capping GPU memory at 16.0 GiB" in caplog.text


# -- the batch size has to reach the process that batches ----------------------
def test_colpali_receives_the_batch_size_env_var():
    """colpali/model.py chunks by embed_batch_size, so it is colpali -- not the
    worker -- whose batch decides peak VRAM.

    Setting it only on ingestion-worker (as it was) tuned the worker's flush
    size and silently left the GPU batch at the default 4, which OOMs under a
    16 GiB cap.
    """
    compose = pathlib.Path("docker/compose.yaml").read_text()
    colpali_block = compose.split("  colpali:", 1)[1].split("\n  vectorstore:", 1)[0]
    assert "DOCRAG_EMBED_BATCH_SIZE" in colpali_block


def test_the_batch_size_default_fits_the_default_cap():
    """Measured on a GB10: batch 2 peaks at 10.74 GiB reserved against 16 GiB;
    batch 4 needs ~15.7 GiB and OOMs.

    The cost is dominated by PaliGemma's LM head, which materialises
    batch x 1031 x 257216 fp32 logits -- 0.99 GiB per page -- that
    ColPali.forward then throws away in favour of hidden_states[-1].
    """
    logits_gib_per_page = 1031 * 257216 * 4 / GIB
    assert logits_gib_per_page == pytest.approx(0.988, abs=0.01)

    weights_and_context_gib = 6.3  # measured: 5.95 reserved + ~0.35 CUDA context
    batch = settings().embed_batch_size
    projected = weights_and_context_gib + batch * logits_gib_per_page
    assert projected < settings().gpu_memory_limit_gib, (
        f"embed_batch_size={batch} projects to {projected:.1f} GiB, over the "
        f"{settings().gpu_memory_limit_gib} GiB cap"
    )


# -- ordering ------------------------------------------------------------------
def test_the_cap_is_applied_before_any_weights_are_loaded(monkeypatch, tmp_path):
    """A cap applied after the load would let the load exceed it."""
    order: list[str] = []
    (tmp_path / "adapter").mkdir()
    (tmp_path / "base").mkdir()

    monkeypatch.setattr(
        ColPaliEmbedder, "_apply_gpu_memory_limit", lambda self: order.append("cap")
    )

    class Loaded:
        def eval(self):
            return self

        def parameters(self):
            import torch

            yield torch.zeros(1)

    def fake_load(self, colpali, base, adapter, device):
        order.append("load")
        return Loaded()

    monkeypatch.setattr(ColPaliEmbedder, "_load_from_paths", fake_load)

    import colpali_engine.models as models

    class FakeProcessor:
        @classmethod
        def from_pretrained(cls, source, *a, **k):
            return cls()

    monkeypatch.setattr(models, "ColPaliProcessor", FakeProcessor)

    ColPaliEmbedder(
        settings(
            colpali_adapter=str(tmp_path / "adapter"),
            colpali_base_model=str(tmp_path / "base"),
            torch_device="cpu",
            allow_cpu_fallback=True,
        )
    ).load()

    assert order == ["cap", "load"]
