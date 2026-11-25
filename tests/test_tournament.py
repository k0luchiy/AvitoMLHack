import numpy as np
import polars as pl
import pytest

from avito_rank.core.config import Config
from avito_rank.training.tournament import (BASE_PAIR_FEATURES, PAIR_EXTRAS, build_pairs,
                                            pair_feature_names, rerank, tournament_config)


def test_pair_features_skip_ids_and_keep_context():
    features = ["category_id", "f1", "f1_rk", "f1_dm", "h_max", "h_max_rk", "unknown", "feed_size"]
    assert pair_feature_names(features) == ["f1", "f1_rk", "f1_dm", "h_max", "h_max_rk", "feed_size"]
    with pytest.raises(ValueError, match="missing"):
        pair_feature_names(features, ["f1", "no_such_column"])


def test_pair_features_cover_the_documented_block():
    assert {"f1", "cos", "h_max", "it_ctr", "cf_sum", "feed_size"} <= set(BASE_PAIR_FEATURES)


def test_build_pairs_are_antisymmetric_and_train_only():
    features = ["f1", "category_id", "cat_share_feed"]
    frame = pl.DataFrame({
        "feed_id": [1] * 6 + [2] * 6,
        "target": [1, 1, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0],
        "category_id": [1, 1, 2, 2, 3, 3, 1, 2, 2, 3, 3, 1],
        "cat_share_feed": [0.5, 0.5, 0.2, 0.2, 0.3, 0.3, 0.1, 0.2, 0.2, 0.3, 0.3, 0.4],
    })
    X = np.arange(12 * 3, dtype=np.float32).reshape(12, 3)
    pairs, labels, pair_feed = build_pairs(frame, X, features, pair_features=["f1"],
                                           neg_per_positive=2, seed=7)
    take = 2
    assert len(pairs) == 2 * 2 * 2 * take  # feeds x positives x negatives x directions
    assert labels.sum() == len(pairs) // 2
    assert set(pair_feed.tolist()) == {1, 2}
    for start in range(0, len(pairs), 2 * take):
        pos, neg = pairs[start:start + take], pairs[start + take:start + 2 * take]
        assert (labels[start:start + take] == 1).all()
        assert (labels[start + take:start + 2 * take] == 0).all()
        assert np.allclose(pos[:, 0], -neg[:, 0])
        assert np.array_equal(pos[:, 1], neg[:, 1])          # same_category is symmetric
        assert np.allclose(pos[:, 2], -neg[:, 2])            # cat_share_diff flips


def test_build_pairs_honours_the_feed_subset():
    features = ["f1", "category_id", "cat_share_feed"]
    frame = pl.DataFrame({
        "feed_id": [1, 1, 1, 2, 2, 2],
        "target": [1, 0, 0, 1, 0, 0],
        "category_id": [1, 2, 2, 1, 2, 2],
        "cat_share_feed": [0.5, 0.2, 0.2, 0.5, 0.2, 0.2],
    })
    X = np.arange(18, dtype=np.float32).reshape(6, 3)
    _, labels, pair_feed = build_pairs(frame, X, features, pair_features=["f1"],
                                       neg_per_positive=2, seed=0, feeds={2})
    assert len(labels) == 4 and set(pair_feed.tolist()) == {2}


class _Stub:
    """P(A beats B) grows with the f1 difference."""

    def predict(self, diff):
        return 1.0 / (1.0 + np.exp(-np.clip(10.0 * diff[:, 0], -30.0, 30.0)))


def _rerank_frame():
    frame = pl.DataFrame({
        "feed_id": [1] * 5,
        "category_id": [1, 1, 2, 2, 2],
        "cat_share_feed": [0.4, 0.4, 0.2, 0.2, 0.2],
    })
    X = np.array([[0.0], [10.0], [20.0], [5.0], [1.0]], np.float32)
    return frame, X


def test_rerank_changes_only_the_top_n_order():
    frame, X = _rerank_frame()
    base = np.array([5.0, 4.0, 3.0, 2.0, 1.0])
    out = rerank(X, frame, ["f1"], base, _Stub(), ["f1"], top_n=3)
    assert np.argsort(-out).tolist() == [2, 1, 0, 3, 4]
    # the finalist set is unchanged; candidates below it keep their base order
    assert set(np.argsort(-base)[:3]) == set(np.argsort(-out)[:3])


def test_rerank_ties_fall_back_to_the_base_order():
    frame, X = _rerank_frame()
    base = np.array([5.0, 4.0, 3.0, 2.0, 1.0])
    out = rerank(X, frame, ["f1"], base, None, ["f1"], top_n=3)
    assert np.argsort(-out).tolist() == [0, 1, 2, 3, 4]


def test_tournament_config_rejects_unknown_keys():
    cfg = Config(tournament={"base": "x", "typo": 1})
    with pytest.raises(ValueError, match="unknown"):
        tournament_config(cfg)


def test_pair_extras_are_part_of_the_pair_width():
    assert PAIR_EXTRAS == ("same_category", "cat_share_diff")


def test_results_render_accepts_pair_train_info(tmp_path):
    from avito_rank.training.report import render

    results = {
        "finished": "2026-11-26T00:00:00", "git": {"commit": "abcdef1", "dirty": False},
        "val": {"ndcg": 0.3, "ndcg_at_10": 0.2, "ndcg_at_30": 0.25},
        "train": {"feeds": 2, "rows": 10, "pairs": 10}, "best_step": 0,
        "n_features": 75, "train_time_sec": 1, "slices": {},
    }
    text = render(results, tmp_path)
    assert "2 / 10" in text
