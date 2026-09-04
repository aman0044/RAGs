"""Mean-pooled compression of a page's late-interaction multivector.

A page is 1031x128. Searching that directly across a corpus means MaxSim against
every stored vector, which is why the notebook's `:memory:` search brute-forced
776,343 vectors per query. Qdrant's "PDF retrieval at scale" pattern stores two
39x128 summaries alongside the full vector, indexes those with HNSW, and reranks
only the top candidates with the full one.

ColPali resizes every page to 448x448, giving a fixed 32x32 image-token grid
(image_seq_length=1024) laid out in raster order, followed by the 7 prompt tokens
of "<image><bos>Describe the image." -- so the split is deterministic. We still
derive it from `processor.image_token_id` and assert the shape, because a silent
mis-split would produce plausible-looking garbage rather than an error.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from docrag.core.config import IMAGE_SEQ_LEN, PATCH_GRID


class PoolingError(ValueError):
    """The image-token layout was not what ColPali is supposed to produce."""


def pool_page(
    embedding: torch.Tensor, image_mask: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compress one page embedding into two pooled multivectors.

    Args:
        embedding: (S, dim) float tensor for a single page.
        image_mask: (S,) bool tensor, True at image-token positions.

    Returns:
        (pooled_rows, pooled_cols), each (PATCH_GRID + n_prompt_tokens, dim) and
        L2-normalised.
    """
    if embedding.ndim != 2:
        raise PoolingError(f"expected (S, dim), got {tuple(embedding.shape)}")
    if image_mask.shape[0] != embedding.shape[0]:
        raise PoolingError(
            f"mask length {image_mask.shape[0]} != sequence length {embedding.shape[0]}"
        )

    n_image_tokens = int(image_mask.sum())
    if n_image_tokens != IMAGE_SEQ_LEN:
        raise PoolingError(
            f"expected {IMAGE_SEQ_LEN} image tokens, found {n_image_tokens}. "
            "The backbone geometry changed; PATCH_GRID must be updated with it."
        )

    dim = embedding.shape[1]
    patches = embedding[image_mask].view(PATCH_GRID, PATCH_GRID, dim)
    tail = embedding[~image_mask]  # prompt tokens, already unit-norm

    # Axis names follow Qdrant's tutorial: "pooled_rows" means the row axis was
    # collapsed, leaving one vector per column position.
    pooled_rows = torch.cat([patches.mean(dim=0), tail])
    pooled_cols = torch.cat([patches.mean(dim=1), tail])

    # The comparator is cosine and MaxSim assumes unit vectors; the mean of unit
    # vectors is not one. F.normalize's eps keeps all-zero rows at zero rather
    # than NaN.
    return F.normalize(pooled_rows, dim=-1), F.normalize(pooled_cols, dim=-1)


def image_token_mask(input_ids: torch.Tensor, image_token_id: int) -> torch.Tensor:
    """Boolean mask of image-token positions for one sequence."""
    return input_ids == image_token_id
