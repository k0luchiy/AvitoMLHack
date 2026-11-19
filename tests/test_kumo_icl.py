"""Context sampling and persistence of the Kumo ICL ranker (no weights, no GPU needed)."""
import numpy as np
import pytest

from avito_rank.models.kumo_icl import KumoICL, sample_context


def _feeds(sizes, positives, seed=0):
    rng = np.random.default_rng(seed)
    y = np.zeros(sum(sizes), np.int64)
    start = 0
    for size, n_pos in zip(sizes, positives):
        y[start + rng.choice(size, n_pos, replace=False)] = 1
        start += size
    return y, np.asarray(sizes)


def test_context_keeps_whole_feeds_all_positives_and_caps_negatives():
    y, groups = _feeds([50, 30, 80, 10, 60], [2, 1, 3, 1, 2])
    rows = sample_context(y, groups, rows=1000, neg_per_feed=5, rng=np.random.default_rng(0))
    feed = np.repeat(np.arange(len(groups)), groups)
    assert np.all(np.diff(rows) > 0)
    for j in np.unique(feed[rows]):
        in_feed = rows[feed[rows] == j]
        assert y[in_feed].sum() == y[feed == j].sum()  # every positive of a picked feed
        assert (y[in_feed] == 0).sum() == min(5, (y[feed == j] == 0).sum())
    assert len(np.unique(feed[rows])) == len(groups)  # budget large enough for all feeds


def test_context_respects_row_budget_and_is_deterministic():
    y, groups = _feeds([40] * 30, [1] * 30)
    a = sample_context(y, groups, rows=60, neg_per_feed=5, rng=np.random.default_rng(3))
    b = sample_context(y, groups, rows=60, neg_per_feed=5, rng=np.random.default_rng(3))
    assert len(a) <= 60 and np.array_equal(a, b)
    assert len(a) == 60  # 6 rows per feed, 10 feeds


def test_context_needs_both_classes():
    y, groups = _feeds([20, 20], [0, 0])
    with pytest.raises(ValueError):
        sample_context(y, groups, rows=100, neg_per_feed=5, rng=np.random.default_rng(0))


def test_save_load_roundtrip(tmp_path):
    model = KumoICL(context_rows=10, draws=2, test_draws=1, device="cpu")
    model.features = ["a", "b"]
    model.contexts = [(np.ones((3, 2), np.float32), np.array([0, 1, 0])),
                      (np.zeros((2, 2), np.float32), np.array([1, 0]))]
    model.save(tmp_path)
    loaded = KumoICL.load(tmp_path)
    assert loaded.features == ["a", "b"] and loaded.test_draws == 1 and loaded.device == "cpu"
    assert len(loaded.contexts) == 2 and np.array_equal(loaded.contexts[1][1], [1, 0])
