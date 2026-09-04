#!/usr/bin/env python
"""Verify the containerised embedder reproduces the notebook's embeddings.

Renders a page, sends it to the running embedder service, then recomputes the
same embedding with ColPali loaded directly in this process (the environment the
notebook used) and compares row by row.

This is the gate that catches dtype drift, a wrong image-preprocessing path, or
the container silently landing on CPU -- all of which produce a service that
works but retrieves differently from the notebook baseline.

Loads ~6 GB of weights locally; run it deliberately, not in CI.

    uv run python scripts/parity_check.py --pdf data/strata-insurance-corpus/docs/policy/<file>.pdf
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import httpx
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from docrag.core.config import COLPALI_DIM, IMAGE_SEQ_LEN  # noqa: E402
from docrag.colpali.schemas import EmbedPagesResponse  # noqa: E402
from docrag.core.codec import unpack  # noqa: E402
from docrag.core.images import to_png_bytes  # noqa: E402
from docrag.core.pdf import iter_pages  # noqa: E402
from docrag.core.wire import INTERNAL_TOKEN_HEADER  # noqa: E402


def remote_embedding(url: str, token: str, png: bytes) -> EmbedPagesResponse:
    """Embed one page through the running colpali service."""
    response = httpx.post(
        f"{url.rstrip('/')}/embed/pages",
        files=[("files", ("page.png", png, "image/png"))],
        headers={INTERNAL_TOKEN_HEADER: token},
        timeout=300,
    )
    response.raise_for_status()
    return EmbedPagesResponse.model_validate(response.json())


def local_embedding(image, model_name: str, base_model: str | None = None):
    """Embed the same page with ColPali loaded in this process, as the baseline.

    Deliberately duplicates `colpali/model.py` rather than importing it: this is
    the notebook's own code path, and reusing the service's would make the
    comparison circular. Loads ~6 GB of weights.

    `base_model` must match how the service was configured, or this compares two
    different models and the mismatch is the check's, not the container's:

    * unset -- one `from_pretrained` on the adapter, letting transformers resolve
      the base. **Note that this path does not apply the adapter's
      `custom_text_proj` LoRA** (the checkpoint key does not match what peft
      expects, so `lora_B` loads as zeros and the delta vanishes).
    * set -- base from disk, adapter merged in via peft, which does apply it.

    The two therefore differ by ~0.96 min row cosine, well below this script's
    0.999 threshold. That is a real difference between two loaders, not drift.
    """
    import torch
    from colpali_engine.models import ColPali, ColPaliProcessor

    device = "cuda" if torch.cuda.is_available() else "cpu"

    if base_model:
        from peft import PeftModel

        print(f"loading base {base_model} locally on {device} ...")
        model = ColPali.from_pretrained(base_model, dtype=torch.bfloat16, device_map={"": device})
        print(f"merging adapter {model_name} ...")
        model = PeftModel.from_pretrained(model, model_name, is_trainable=False)
        model = model.merge_and_unload().eval()
    else:
        print(f"loading {model_name} locally on {device} ...")
        model = ColPali.from_pretrained(
            model_name, dtype=torch.bfloat16, device_map={"": device}
        ).eval()

    # Processor files ship with the adapter; the base repo is weights only.
    processor = ColPaliProcessor.from_pretrained(model_name)

    with torch.no_grad():
        inputs = processor.process_images(images=[image])
        input_ids = inputs["input_ids"]
        embedding = model(**inputs.to(model.device))[0]

    from docrag.colpali.pooling import image_token_mask, pool_page

    mask = image_token_mask(input_ids[0].to(embedding.device), processor.image_token_id)
    rows, cols = pool_page(embedding.float(), mask)
    to_np = lambda t: t.detach().to(torch.float32).cpu().numpy()  # noqa: E731
    return to_np(embedding), to_np(rows), to_np(cols)


def compare(name: str, local: np.ndarray, remote: np.ndarray, threshold: float) -> bool:
    """Report whether two multivectors agree, and return True if they do.

    Judged on the *worst* row cosine, not the mean: a single diverged row is a
    real bug that an average over 1031 rows would hide.
    """
    if local.shape != remote.shape:
        print(f"  {name}: FAIL shape {local.shape} != {remote.shape}")
        return False
    # Both sides are L2-normalised, so a row-wise dot product is the cosine.
    cosines = np.sum(local * remote, axis=1) / (
        np.linalg.norm(local, axis=1) * np.linalg.norm(remote, axis=1) + 1e-12
    )
    worst = float(cosines.min())
    ok = worst >= threshold
    print(
        f"  {name}: {'ok  ' if ok else 'FAIL'} shape={local.shape} "
        f"min_cos={worst:.6f} mean_cos={cosines.mean():.6f}"
    )
    return ok


def main() -> int:
    """Check the containerised model reproduces the notebook's embeddings.

    Non-zero exit means the service is not reproducing the baseline that every
    committed retrieval number was measured against. Needs a GPU and the
    running stack.
    """
    parser = argparse.ArgumentParser()
    parser.add_argument("--pdf", type=Path, required=True)
    parser.add_argument("--page", type=int, default=1)
    parser.add_argument("--colpali-url", default="http://localhost:8001")
    # colpali only accepts callers presenting the internal service token.
    parser.add_argument("--internal-token", default=os.environ.get("DOCRAG_INTERNAL_TOKEN", ""))
    parser.add_argument(
        "--adapter",
        default=(
            os.environ.get("DOCRAG_COLPALI_ADAPTER")
            or os.environ.get("DOCRAG_COLPALI_MODEL_NAME")
            or os.environ.get("DOCRAG_COLPALI_MODEL")
            or "vidore/colpali-v1.3"
        ),
        help="adapter: a repo id, or a local adapter directory "
        "(matches the service's DOCRAG_COLPALI_ADAPTER)",
    )
    parser.add_argument(
        "--base-model",
        default=os.environ.get("DOCRAG_COLPALI_BASE_MODEL"),
        help="base weights directory. Must match the service's "
        "DOCRAG_COLPALI_BASE_MODEL, or the two sides load different models.",
    )
    parser.add_argument("--dpi", type=int, default=150)
    parser.add_argument("--threshold", type=float, default=0.999)
    args = parser.parse_args()

    image = None
    for number, rendered in iter_pages(args.pdf.read_bytes(), args.dpi):
        if number == args.page:
            image = rendered
            break
    if image is None:
        parser.error(f"{args.pdf} has no page {args.page}")

    print(f"page {args.page} of {args.pdf.name} rendered at {args.dpi} dpi -> {image.size}")

    remote = remote_embedding(args.colpali_url, args.internal_token, to_png_bytes(image))
    page = remote.pages[0]
    full_remote = unpack(page.full)

    expected = (IMAGE_SEQ_LEN + 7, COLPALI_DIM)
    print(f"remote full shape {full_remote.shape} (notebook measured {expected})")
    print(
        "local loader: "
        + (
            f"base={args.base_model} + merged adapter"
            if args.base_model
            else f"{args.adapter} alone (custom_text_proj LoRA NOT applied -- see docstring)"
        )
    )

    local_full, local_rows, local_cols = local_embedding(image, args.adapter, args.base_model)

    print("\ncomparing:")
    results = [
        compare("full       ", local_full, full_remote, args.threshold),
        compare("pooled_rows", local_rows, unpack(page.pooled_rows), args.threshold),
        compare("pooled_cols", local_cols, unpack(page.pooled_cols), args.threshold),
    ]

    if all(results):
        print("\nPASS: the colpali service matches the local model.")
        return 0
    print("\nFAIL: embeddings diverge; the container is not reproducing the baseline.")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
