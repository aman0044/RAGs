"""ColPali as a single GPU-resident singleton.

One instance serves both the ingest path and the query path -- loading it in the
API and the worker separately would mean two ~6 GB copies of the same weights.
"""

from __future__ import annotations

import asyncio
import logging
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from docrag.core.config import Settings
from docrag.colpali.pooling import image_token_mask, pool_page
from docrag.colpali.schemas import ColpaliHealth, PageEmbedding
from docrag.core.schemas import PackedArray
from docrag.core.codec import pack

log = logging.getLogger(__name__)


class ModelNotReadyError(RuntimeError):
    """An embedding was requested before `load()` finished."""


class ColPaliEmbedder:
    """Wraps the model with the two things a service needs and a notebook doesn't:
    an explicit device contract, and serialised access to the GPU."""

    def __init__(self, settings: Settings) -> None:
        """Prepare the wrapper without touching the GPU.

        Loading is deliberately not done here: it is slow and fallible, and the
        service must be able to fail its own startup over it.
        """
        self._settings = settings
        self._model = None
        self._processor = None
        # A single CUDA context cannot safely interleave forward passes from
        # concurrent requests. Queue depth on this lock is the backpressure signal.
        self._gpu_lock = asyncio.Lock()

    # -- lifecycle -----------------------------------------------------------
    def load(self) -> None:
        """Load the weights onto the configured device, or refuse to serve.

        Blocking and slow (~30-60s from a warm HF cache). Raises if the model
        did not land on CUDA, because a service that is up but running at CPU
        speed is the failure mode most likely to go unnoticed.
        """
        from colpali_engine.models import ColPali, ColPaliProcessor

        settings = self._settings
        adapter = settings.colpali_adapter_source
        base = settings.colpali_base_model
        device = settings.torch_device

        # Before any weight touches the device: a cap applied afterwards would
        # let the load itself exceed the ceiling it is supposed to enforce.
        self._apply_gpu_memory_limit()

        if base:
            _require_dir(base, "DOCRAG_COLPALI_BASE_MODEL")
            _require_dir(adapter, "DOCRAG_COLPALI_ADAPTER")
            log.info(
                "loading %s from disk: base=%s adapter=%s onto %s",
                settings.colpali_model_name,
                base,
                adapter,
                device,
            )
            model = self._load_from_paths(ColPali, base, adapter, device)
        else:
            # Half-configured is easy to do by accident and looks like it worked,
            # so say out loud that the cache is still in the picture.
            if settings.colpali_adapter:
                log.warning(
                    "DOCRAG_COLPALI_ADAPTER is set but DOCRAG_COLPALI_BASE_MODEL is not, "
                    "so the base still resolves by repo id through the HF cache. "
                    "Set both to load entirely from disk."
                )
            log.info(
                "loading %s onto %s (resolving the base through the HF cache)", adapter, device
            )
            model = self._load_by_name(ColPali, adapter, device)

        self._model = model.eval()
        # The processor files (tokenizer, preprocessor_config) live with the
        # adapter, not the base -- the base repo ships weights only.
        self._processor = ColPaliProcessor.from_pretrained(adapter)

        actual = next(self._model.parameters()).device
        if actual.type != "cuda" and not self._settings.allow_cpu_fallback:
            raise RuntimeError(
                f"model landed on {actual}, not CUDA. Refusing to serve at CPU speed; "
                "set DOCRAG_ALLOW_CPU_FALLBACK=true to override."
            )
        log.info("loaded; parameters on %s", actual)

    def _apply_gpu_memory_limit(self) -> None:
        """Cap this process's share of the GPU, per `gpu_memory_limit_gib`.

        `set_per_process_memory_fraction` takes a fraction of *total* device
        memory, so the configured absolute limit is converted here -- which also
        means the same setting yields the same ceiling on a different GPU.

        A no-op on CPU, and skipped when the limit is at or above the device's
        capacity: setting a fraction of 1.0 or more buys nothing and would only
        obscure the log.
        """
        limit_gib = self._settings.gpu_memory_limit_gib
        if limit_gib is None:
            log.info("no GPU memory cap configured")
            return

        device = torch.device(self._settings.torch_device)
        if device.type != "cuda":
            return

        total = torch.cuda.get_device_properties(device).total_memory
        wanted = limit_gib * 1024**3
        if wanted >= total:
            log.warning(
                "gpu_memory_limit_gib=%.1f is >= the device's %.1f GiB; not capping",
                limit_gib,
                total / 1024**3,
            )
            return

        fraction = wanted / total
        torch.cuda.set_per_process_memory_fraction(fraction, device.index or 0)
        # Logged before the load, so an OOM traceback is preceded by the cap that
        # caused it -- otherwise "CUDA out of memory" on a 121 GiB card is baffling.
        log.info(
            "capping GPU memory at %.1f GiB of %.1f GiB (fraction %.4f)",
            limit_gib,
            total / 1024**3,
            fraction,
        )

    def _load_by_name(self, ColPali, name: str, device: str):
        """Load whatever `name` points at, letting transformers resolve the base.

        `name` is the adapter (a repo id or a local adapter directory), so this
        path reads `base_model_name_or_path` out of adapter_config.json and
        fetches the base by repo id -- i.e. it needs a warm HF cache.
        """
        return _from_pretrained(ColPali, name, device)

    def _load_from_paths(self, ColPali, base: str, adapter: str, device: str):
        """Load the base from an explicit directory, then merge the LoRA into it.

        Two steps rather than one so no part of the load consults the hub, the
        HF cache, or the adapter config's `base_model_name_or_path` -- that field
        is a repo id and would send us straight back to the cache even with the
        adapter sitting on local disk.

        The adapter is merged (`W + BA` folded into the base weights) rather than
        left wrapped: an unmerged PeftModel computes the LoRA branch on every
        forward pass for no benefit at inference time.
        """
        from peft import PeftModel

        model = _from_pretrained(ColPali, base, device)
        model = PeftModel.from_pretrained(model, adapter, is_trainable=False)
        return model.merge_and_unload()

    @property
    def ready(self) -> bool:
        """Are both the model and its processor loaded?"""
        return self._model is not None and self._processor is not None

    def health(self) -> ColpaliHealth:
        """Report the live device and dtype, not the configured ones.

        `resident_on_gpu` is read off the actual parameters, so an offload that
        happened after startup still shows up as degraded.
        """
        if not self.ready:
            raise ModelNotReadyError("model not loaded")
        device = next(self._model.parameters()).device
        on_gpu = device.type == "cuda"
        reserved_gib = torch.cuda.memory_reserved(device) / 1024**3 if on_gpu else None
        return ColpaliHealth(
            status="ok" if on_gpu else "degraded",
            gpu_memory_limit_gib=self._settings.gpu_memory_limit_gib if on_gpu else None,
            # What the caching allocator currently holds, not peak -- compare it
            # against the limit to see how much headroom is left.
            gpu_memory_reserved_gib=(round(reserved_gib, 2) if reserved_gib is not None else None),
            # The name, not the path: a caller wants to know *which* model is
            # serving, and a path tells them where this container's disk is.
            model=self._settings.colpali_model_name,
            device=str(device),
            dtype=str(next(self._model.parameters()).dtype),
            resident_on_gpu=on_gpu,
        )

    # -- embedding -----------------------------------------------------------
    async def embed_pages(self, images: list[Image.Image]) -> list[PageEmbedding]:
        """Document-side: full multivector plus the two pooled summaries."""
        results: list[PageEmbedding] = []
        for chunk in _chunks(images, self._settings.embed_batch_size):
            async with self._gpu_lock:
                results.extend(await asyncio.to_thread(self._embed_pages_sync, chunk))
        return results

    async def embed_texts(self, texts: list[str]) -> list[PackedArray]:
        """Query-side: no pooling, a query multivector is already small."""
        async with self._gpu_lock:
            return await asyncio.to_thread(self._embed_texts_sync, texts)

    # -- blocking implementations (run in a worker thread) -------------------
    def _embed_pages_sync(self, images: list[Image.Image]) -> list[PageEmbedding]:
        """Forward pass plus pooling for one batch. Blocking; call in a thread.

        The image-token mask is derived per sequence from the processor's own
        `image_token_id` rather than assumed from the geometry, so a backbone
        change fails loudly in `pool_page` instead of silently mis-splitting.
        """
        if not self.ready:
            raise ModelNotReadyError("model not loaded")

        with torch.no_grad():
            inputs = self._processor.process_images(images=images)
            input_ids = inputs["input_ids"]
            embeddings = self._model(**inputs.to(self._model.device))

            out: list[PageEmbedding] = []
            for index, embedding in enumerate(embeddings):
                mask = image_token_mask(
                    input_ids[index].to(embedding.device), self._processor.image_token_id
                )
                pooled_rows, pooled_cols = pool_page(embedding.float(), mask)
                out.append(
                    PageEmbedding(
                        full=pack(_to_numpy(embedding)),
                        pooled_rows=pack(_to_numpy(pooled_rows)),
                        pooled_cols=pack(_to_numpy(pooled_cols)),
                    )
                )
        return out

    def _embed_texts_sync(self, texts: list[str]) -> list[PackedArray]:
        """Forward pass for a batch of queries. Blocking; call in a thread."""
        if not self.ready:
            raise ModelNotReadyError("model not loaded")

        with torch.no_grad():
            inputs = self._processor.process_queries(texts=texts)
            embeddings = self._model(**inputs.to(self._model.device))
            attention = inputs["attention_mask"]

        packed: list[PackedArray] = []
        for index, embedding in enumerate(embeddings):
            # Drop padded positions: ColPali zeroes them, and a zero vector still
            # costs a full MaxSim column at query time for no contribution.
            keep = attention[index].to(embedding.device).bool()
            packed.append(pack(_to_numpy(embedding[keep])))
        return packed


def _require_dir(path: str, setting: str) -> None:
    """Fail before a 6 GB load with a message that says what to do about it."""
    if not Path(path).is_dir():
        raise FileNotFoundError(
            f"{setting}={path!r} is not a directory.\n"
            "Export the weights first:  uv run python scripts/export_colpali_weights.py\n"
            "(and check docker/compose.yaml mounts ./models into the container)"
        )


def _from_pretrained(ColPali, source: str, device: str):
    """Load a full ColPali checkpoint onto one device.

    Never device_map="auto": accelerate will quietly offload to CPU/disk when
    memory is tight, leaving a service that is up but ~100x slower. The
    committed notebook contains exactly that warning.
    """
    try:
        return ColPali.from_pretrained(source, dtype=torch.bfloat16, device_map={"": device})
    except TypeError:  # older transformers spells it torch_dtype
        return ColPali.from_pretrained(source, torch_dtype=torch.bfloat16, device_map={"": device})


def _to_numpy(tensor: torch.Tensor) -> np.ndarray:
    """Detach to a host float32 array, the input `codec.pack` expects.

    Via float32 rather than straight to float16: bfloat16 has no numpy
    equivalent, so the cast has to happen while it is still a tensor.
    """
    return tensor.detach().to(torch.float32).cpu().numpy()


def _chunks(items: list, size: int) -> list[list]:
    """Split a request into GPU-sized batches, so VRAM bounds the batch, not the caller."""
    return [items[i : i + size] for i in range(0, len(items), size)]
