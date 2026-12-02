"""Equivalence tests for the O(N log N) in-feed numeric blocks (no [B, N, N, F] tensors)."""
import pytest

torch = pytest.importorskip("torch")

from avito_rank.nn import components as components  # noqa: E402
from avito_rank.nn.components import (  # noqa: E402
    N_CATEGORIES,
    _category_gap_features,
    _relative_feed_features,
)
from avito_rank.nn.solo_transformer import _feed_dm_rk  # noqa: E402
from test_feed_graph import make_batch  # noqa: E402


def _relative_reference(values: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    """Naive O(B * N^2 * F) reference used before the sort/searchsorted rewrite."""
    count = valid.sum(1, keepdim=True).clamp_min(1)
    averages = torch.where(valid, values, 0.0).sum(1, keepdim=True) / count
    left = values[:, :, None, :]
    right = values[:, None, :, :]
    ranks = ((right < left).float() + 0.5 * (right == left).float()) * valid[:, None, :, :]
    ranks = (ranks.sum(2) + 0.5) / count
    return torch.cat([
        torch.where(valid, values - averages, 0.0),
        torch.where(valid, ranks, 0.0),
    ], dim=-1)


def _gapcat_reference(values, valid, category, valid_cat):
    """Naive loop reference for x - max(x) inside (feed, category)."""
    b, n, f = values.shape
    out = torch.zeros_like(values)
    valid_both = valid & valid_cat[..., None]
    for bi in range(b):
        for ci in range(n):
            if not bool(valid_cat[bi, ci]):
                continue
            for fi in range(f):
                if not bool(valid[bi, ci, fi]):
                    continue
                same = (category[bi] == category[bi, ci]) & valid_both[bi, :, fi]
                leader = values[bi, :, fi][same].max()
                if torch.isfinite(leader):
                    out[bi, ci, fi] = values[bi, ci, fi] - leader
    return out


def _dm_rk_reference(values, valid):
    """Naive pairwise reference for the Solo tabular _dm/_rk block."""
    count = valid.sum(1, keepdim=True).clamp_min(1).float()
    mean = torch.where(valid, values, 0.0).sum(1, keepdim=True) / count
    dm = torch.where(valid, values - mean, float("nan"))
    left = values[:, :, None]
    right = values[:, None, :]
    valid_j = valid[:, None, :]
    less = (right < left).float() * valid_j
    equal = (right == left).float() * valid_j
    rank = (less.sum(dim=2) + 0.5 * equal.sum(dim=2) + 0.5) / count
    rk = torch.where(valid, rank, float("nan"))
    return dm, rk


def _relative_case():
    torch.manual_seed(11)
    b, n, f = 4, 10, 5
    values = torch.randn(b, n, f)
    valid = torch.ones(b, n, f, dtype=torch.bool)

    # Feed 0: heavy ties across several features and negative/zero values.
    values[0, 2, :] = values[0, 5, :]
    values[0, 7, :] = 0.0
    values[0, 1, 0] = -0.0
    values[0, 4, 0] = 0.0
    # Feed 1: invalid tail with NaN/Inf, one invalid slot in the middle.
    values[1, 6:, :] = float("nan")
    values[1, 3, 2] = float("inf")
    valid[1, 6:] = False
    valid[1, 3, 2] = False
    values[1, 2, 4] = float("-inf")
    valid[1, 2, 4] = False
    # Feed 2: completely invalid.
    valid[2] = False
    # Feed 3: N = 1 logically (only the first slot is valid).
    valid[3, 1:] = False
    return values, valid


def test_relative_feed_features_matches_pairwise_reference():
    values, valid = _relative_case()
    expected = _relative_reference(values, valid)
    got = _relative_feed_features(values, valid)
    torch.testing.assert_close(got, expected, atol=1e-6, rtol=1e-6)


def test_relative_feed_features_shape_and_invalid_zeros():
    values, valid = _relative_case()
    got = _relative_feed_features(values, valid)
    assert got.shape == (4, 10, 2 * 5)
    for part in (got[..., :5], got[..., 5:]):
        assert torch.equal(part[~valid], torch.zeros_like(part[~valid]))
    assert torch.isfinite(got).all()


def test_category_gap_features_matches_loop_reference():
    torch.manual_seed(12)
    b, n, f = 3, 9, 4
    values = torch.randn(b, n, f)
    valid = torch.ones(b, n, f, dtype=torch.bool)
    category = torch.tensor([
        [3, 3, 3, 7, 7, -1, 54, 54, 2],
        [0, 0, 0, 0, 1, 1, 2, 2, 2],
        [5, 6, 7, 8, 9, 10, 11, 12, 13],
    ])
    valid_cat = (category >= 0) & (category < N_CATEGORIES)
    # A category with a single valid candidate must yield gap = 0.
    valid_cat[0, 4] = False
    # Ties for the category leader: all leaders get 0, the rest a negative gap.
    values[1, 2, 0] = values[1, 0, 0]
    # Invalid feature slot inside an otherwise valid category.
    valid[2, 3, 1] = False
    values[2, 3, 1] = float("nan")

    expected = _gapcat_reference(values, valid, category, valid_cat)
    got = _category_gap_features(values, valid, category, valid_cat)
    torch.testing.assert_close(got, expected, atol=1e-6, rtol=1e-6)
    assert torch.equal(got[~valid], torch.zeros_like(got[~valid]))
    assert got[0, :, :][category[0, :] < 0].eq(0).all()


def test_compute_feed_numeric_features_chunking_is_exact(monkeypatch):
    batch = make_batch(b=3, c=9, h=11)
    batch["c_missing"][0, 2] = 1.0
    batch["h_missing"][1, 3:7] = 1.0
    batch["floats"][2, 5, 1] = float("nan")

    monkeypatch.setattr(components, "_PAIR_CHUNK", 10_000)
    full, full_skip = components.compute_feed_numeric_features(batch)
    monkeypatch.setattr(components, "_PAIR_CHUNK", 2)
    chunked, chunked_skip = components.compute_feed_numeric_features(batch)

    # Rank columns are discrete: a ~1e-7 matmul difference can flip an exact tie between
    # symmetric cosine maxima, so only those columns get a half-rank tolerance.
    rk_end = components._RK_OFFSET + len(components._CONT_INDICES)
    raw_cols = [*range(components._RK_OFFSET), *range(rk_end, components.N_NUMERIC_FEATURES)]
    torch.testing.assert_close(chunked[..., raw_cols], full[..., raw_cols], atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(
        chunked[..., components._RK_OFFSET:rk_end],
        full[..., components._RK_OFFSET:rk_end],
        atol=0.25,
        rtol=0,
    )
    raw_skip = [j for j, i in enumerate(components.SKIP_INDICES)
                if not components._RK_OFFSET <= i < rk_end]
    rk_skip = [j for j, i in enumerate(components.SKIP_INDICES)
               if components._RK_OFFSET <= i < rk_end]
    torch.testing.assert_close(
        chunked_skip[..., raw_skip], full_skip[..., raw_skip], atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(
        chunked_skip[..., rk_skip], full_skip[..., rk_skip], atol=0.25, rtol=0)


def test_feed_dm_rk_matches_pairwise_reference():
    torch.manual_seed(13)
    b, n = 4, 12
    values = torch.randn(b, n)
    valid = torch.ones(b, n, dtype=torch.bool)
    # Ties, negative values, invalid NaN/Inf tail, fully invalid feed, and N = 1.
    values[0, 3] = values[0, 6]
    values[0, 1] = -0.0
    values[0, 2] = 0.0
    values[1, 7:] = float("nan")
    values[1, 4] = float("inf")
    valid[1, 7:] = False
    valid[1, 4] = False
    valid[2] = False
    valid[3, 1:] = False

    expected_dm, expected_rk = _dm_rk_reference(values, valid)
    got_dm, got_rk = _feed_dm_rk(values, valid)
    torch.testing.assert_close(got_dm, expected_dm, atol=1e-6, rtol=1e-6, equal_nan=True)
    torch.testing.assert_close(got_rk, expected_rk, atol=1e-6, rtol=1e-6, equal_nan=True)


def test_aging_aware_tabular_encoder_exported_from_components_and_solo():
    from avito_rank.nn import solo_transformer

    assert components._feed_dm_rk is solo_transformer._feed_dm_rk
    assert components.AgingAwareTabularEncoder is solo_transformer.AgingAwareTabularEncoder
