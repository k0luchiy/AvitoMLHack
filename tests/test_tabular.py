import polars as pl
import pytest

from avito_rank.features.tabular import load_table


def write_shard(folder, with_pos: bool):
    folder.mkdir(parents=True)
    frame = pl.DataFrame({
        "feed_id": [1, 1, 1, 2, 2], "timestamp": [10] * 5, "user_id": [7] * 5, "item_id": [11, 12, 13, 21, 22],
        "category_id": pl.Series([1, 2, 1, 3, 3], dtype=pl.Int8), "f1": [0.1, 0.2, 0.3, 0.4, 0.5],
        "target": pl.Series([1, 0, 0, 0, 1], dtype=pl.Int8),
    })
    if with_pos:
        frame = frame.with_columns(pl.Series("pos", [0, 5, 9, 2, 3], dtype=pl.Int16))
    frame.write_parquet(folder / "0000.parquet")


@pytest.fixture
def cache(tmp_path, monkeypatch):
    monkeypatch.setenv("AVITO_WORK_DIR", str(tmp_path))
    write_shard(tmp_path / "features" / "t" / "train", with_pos=True)
    write_shard(tmp_path / "features" / "t" / "val", with_pos=False)


def test_pos_is_not_a_feature_by_default(cache):
    cfg = {"feature_version": "t", "context": False}
    assert "pos" not in load_table("train", cfg).features
    assert "pos" not in load_table("val", cfg).features
    assert "item_id" not in load_table("train", cfg).features


def test_groups_are_signed_for_numpy_repeat(cache):
    import numpy as np

    groups = load_table("train", {"feature_version": "t", "context": False}).groups
    assert groups.dtype == np.int64
    assert groups.tolist() == [3, 2]  # feeds 1 and 2, rows are sorted by feed
    # the CatBoost path does exactly this; uint64 repeats raised TypeError on NumPy 2
    assert np.repeat(np.arange(len(groups), dtype=np.int64), groups).tolist() == [0, 0, 0, 1, 1]


def test_pos_feature_uses_real_pos_in_train_and_constant_elsewhere(cache):
    cfg = {"feature_version": "t", "context": False, "pos_feature": True, "pos_inference_value": 4}
    train, val = load_table("train", cfg), load_table("val", cfg)
    assert train.features == val.features and "pos" in train.features
    assert train.frame["pos"].to_list() == [0, 5, 9, 2, 3]
    assert val.frame["pos"].unique().to_list() == [4]


def test_targeted_negative_budget_for_large_feeds(tmp_path, monkeypatch):
    monkeypatch.setenv("AVITO_WORK_DIR", str(tmp_path))
    folder = tmp_path / "features" / "t" / "train"
    folder.mkdir(parents=True)
    feed = [1] * 6 + [2] * 3
    target = [1, 0, 0, 0, 0, 0, 1, 0, 0]
    pl.DataFrame({
        "feed_id": feed, "timestamp": [10] * 9, "user_id": [7] * 9,
        "item_id": list(range(100, 109)), "category_id": pl.Series([1] * 9, dtype=pl.Int8),
        "f1": [0.1] * 9, "target": pl.Series(target, dtype=pl.Int8),
    }).write_parquet(folder / "0000.parquet")
    cfg = {"feature_version": "t", "context": False, "neg_per_feed": 1,
           "neg_per_feed_large": 3, "large_feed_threshold": 4}
    frame = load_table("train", cfg, seed=0).frame
    counts = frame.group_by("feed_id").agg((pl.col("target") == 0).sum().alias("neg"))
    neg = dict(zip(counts["feed_id"].to_list(), counts["neg"].to_list()))
    assert neg[1] == 3 and neg[2] == 1
