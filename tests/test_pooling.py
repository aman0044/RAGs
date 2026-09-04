"""Mean-pooled compression of a page multivector.

Runs on CPU with a synthetic embedding: the geometry is what matters, not the
weights, so this needs no model and no GPU.
"""

from __future__ import annotations

import pytest
import torch

from docrag.core.config import COLPALI_DIM, IMAGE_SEQ_LEN, PATCH_GRID
from docrag.colpali.pooling import PoolingError, image_token_mask, pool_page

N_PROMPT_TOKENS = 7  # "<image><bos>Describe the image."
SEQ_LEN = IMAGE_SEQ_LEN + N_PROMPT_TOKENS  # 1031, as measured in the notebook


def _page_embedding() -> tuple[torch.Tensor, torch.Tensor]:
    """A synthetic (embedding, image_mask) pair with ColPali's real geometry.

    Unit-norm rows and a fixed seed, so the pooling assertions are about the
    maths rather than about any particular page.
    """
    torch.manual_seed(0)
    embedding = torch.nn.functional.normalize(torch.randn(SEQ_LEN, COLPALI_DIM), dim=-1)
    mask = torch.zeros(SEQ_LEN, dtype=torch.bool)
    mask[:IMAGE_SEQ_LEN] = True  # PaliGemma puts image tokens first
    return embedding, mask


def test_pooled_shapes_match_the_collection_schema():
    embedding, mask = _page_embedding()
    rows, cols = pool_page(embedding, mask)

    expected = (PATCH_GRID + N_PROMPT_TOKENS, COLPALI_DIM)
    assert rows.shape == expected == (39, 128)
    assert cols.shape == expected


def test_pooled_vectors_are_unit_norm():
    # The comparator is cosine; the mean of unit vectors is not unit, so pooling
    # must renormalise or MaxSim scores are silently skewed.
    embedding, mask = _page_embedding()
    for pooled in pool_page(embedding, mask):
        norms = pooled.norm(dim=-1)
        assert torch.allclose(norms, torch.ones_like(norms), atol=1e-5)


def test_prompt_tokens_are_preserved_verbatim():
    embedding, mask = _page_embedding()
    rows, cols = pool_page(embedding, mask)
    tail = embedding[IMAGE_SEQ_LEN:]
    assert torch.allclose(rows[PATCH_GRID:], tail, atol=1e-6)
    assert torch.allclose(cols[PATCH_GRID:], tail, atol=1e-6)


def test_row_and_column_pooling_collapse_different_axes():
    """A page with a horizontal gradient must look different along each axis."""
    grid = torch.zeros(PATCH_GRID, PATCH_GRID, COLPALI_DIM)
    for column in range(PATCH_GRID):
        grid[:, column, 0] = column  # varies across columns, constant down rows
    embedding = torch.cat(
        [grid.reshape(IMAGE_SEQ_LEN, COLPALI_DIM), torch.zeros(N_PROMPT_TOKENS, COLPALI_DIM)]
    )
    embedding[:, 1] = 1.0  # keep every row non-zero so normalise is well-defined
    mask = torch.zeros(embedding.shape[0], dtype=torch.bool)
    mask[:IMAGE_SEQ_LEN] = True

    rows, cols = pool_page(embedding, mask)
    # Collapsing rows keeps the column-to-column variation; collapsing columns
    # averages it away.
    assert rows[:PATCH_GRID, 0].std() > 0.1
    assert cols[:PATCH_GRID, 0].std() < 1e-5


def test_wrong_image_token_count_fails_loudly():
    # A silent mis-split would produce plausible-looking garbage rather than an
    # error, so this must raise rather than reshape whatever it was handed.
    embedding, mask = _page_embedding()
    mask[0] = False
    with pytest.raises(PoolingError, match="expected 1024 image tokens"):
        pool_page(embedding, mask)


def test_mask_length_is_validated():
    embedding, _ = _page_embedding()
    with pytest.raises(PoolingError, match="mask length"):
        pool_page(embedding, torch.ones(5, dtype=torch.bool))


def test_image_token_mask_selects_the_right_positions():
    input_ids = torch.tensor([257152, 257152, 2, 5, 9])
    mask = image_token_mask(input_ids, 257152)
    assert mask.tolist() == [True, True, False, False, False]
