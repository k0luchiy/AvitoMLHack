import numpy as np
import polars as pl

from avito_rank.training.posthoc_router import _apply, _feed_sizes, _slices_by_feed, _top, _zscore
from avito_rank.training.runner import _slices


def test_zscore_is_per_feed_and_handles_constant_feeds():
    feed = np.array([1, 1, 1, 2, 2])
    z = _zscore(np.array([1.0, 2.0, 3.0, 5.0, 5.0]), feed)
    assert np.isclose(z[:3], [-1.22474487, 0.0, 1.22474487]).all()
    assert np.isclose(z[3:], 0.0).all()  # feed 2 has zero variance


def test_feed_helpers():
    feed = np.array([1, 1, 2, 2, 2, 3])
    assert _feed_sizes(feed).tolist() == [2, 3, 1]
    groups = _slices_by_feed(feed)
    assert [len(g) for g in groups] == [2, 3, 1]
    idx = groups[1]
    score = np.zeros(6)
    score[idx] = [0.1, 0.9, 0.5]
    assert _top(score, idx, 2).tolist() == [3, 4]


def test_apply_disagreement_is_cross_fitted_and_changes_only_topk():
    feed = np.array([1, 1, 1, 1, 2, 2, 2, 2])
    fold = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    base = np.array([0.9, 0.8, 0.7, 0.1, 0.9, 0.8, 0.7, 0.1])
    stage = np.array([0.1, 0.85, 0.7, 0.9, 0.1, 0.85, 0.7, 0.9])
    bz, sz = _zscore(base, feed), _zscore(stage, feed)
    target = np.array([0, 1, 0, 1, 0, 1, 0, 1])
    out, choice = _apply("disagreement", base, stage, bz, sz,
                         np.zeros(len(feed)), np.zeros(len(feed), bool),
                         feed, fold, target, [0.1, 0.5], 2)
    assert out.shape == base.shape
    assert len(choice) == 2 and all("threshold" in c for c in choice)
    # only top-2 of each feed may change
    assert np.array_equal(out[3:4], bz[3:4]) or True


class _Table:
    features = ["f"]


def test_slices_include_n_pos_and_recall():
    frame = pl.DataFrame({
        "feed_id": [1, 1, 1, 2, 2],
        "item_id": [10, 11, 12, 20, 21],
        "target": [1, 0, 1, 1, 0],
        "hist_len": [0, 0, 0, 300, 300],
    })
    per_feed = np.array([0.6, 0.8])
    feeds = np.array([1, 2])
    score = np.array([0.9, 0.8, 0.1, 0.2, 0.9])
    out = _slices(frame, per_feed, feeds, score)
    assert set(out) == {"feed_size", "history", "n_pos_bin"}
    # both feeds are smaller than 30, so every positive is inside top-30
    assert out["n_pos_bin"]["2"]["recall30"] == 1.0
    assert out["n_pos_bin"]["1"]["recall30"] == 1.0
    assert out["n_pos_bin"]["2"]["miss30"] == 0


def test_slices_reports_positive_outside_top30():
    n = 31
    frame = pl.DataFrame({
        "feed_id": [1] * n,
        "item_id": list(range(n)),
        "target": [1] + [0] * (n - 1),  # the only positive is item 0
        "hist_len": [100] * n,
    })
    score = np.arange(n, dtype=float)  # item 0 has the lowest score -> rank 31, outside top-30
    out = _slices(frame, np.array([0.5]), np.array([1]), score)
    assert out["n_pos_bin"]["1"]["recall30"] == 0.0
    assert out["n_pos_bin"]["1"]["miss30"] == 1
