import numpy as np
import polars as pl
import pytest

from avito_rank.features.item_stats import msk_timestamp
from avito_rank.features.tabular import load_table


def shard(feeds, seed, start):
    """Feeds with interleaved ids across shards (shards are random in time)."""
    rng = np.random.default_rng(seed)
    rows = []
    for feed in feeds:
        m = int(rng.integers(5, 12))
        ts = msk_timestamp("2026-09-18") if feed % 3 else msk_timestamp("2026-09-10")
        for j in range(m):
            rows.append({"feed_id": feed, "timestamp": ts, "user_id": feed % 7, "item_id": start + feed * 100 + j,
                         "category_id": int(rng.integers(1, 4)), "f1": float(rng.normal()), "h_max": float(rng.normal()),
                         "target": int(j == 0 or rng.random() < 0.1), "pos": j})
    return pl.DataFrame(rows).with_columns(pl.col("category_id").cast(pl.Int8), pl.col("target").cast(pl.Int8),
                                           pl.col("pos").cast(pl.Int16), pl.col("f1", "h_max").cast(pl.Float32))


@pytest.fixture
def cache(tmp_path, monkeypatch):
    monkeypatch.setenv("AVITO_WORK_DIR", str(tmp_path))
    for split in ("train", "val"):
        folder = tmp_path / "features" / "t" / split
        folder.mkdir(parents=True)
        extra = tmp_path / "features" / "x" / split
        extra.mkdir(parents=True)
        for i, feeds in enumerate([[5, 1, 9, 12], [3, 7, 2], [11, 4, 8, 6, 10]]):
            frame = shard(feeds, i, 0)
            if i == 1:  # an older builder wrote columns in another order
                frame = frame.select(list(reversed(frame.columns)))
            if split == "val":
                frame = frame.drop("pos")
            frame.write_parquet(folder / f"{i:04d}.parquet")
            frame.select("feed_id", "item_id", "user_id", (pl.col("f1") * 2).alias("f1"),
                         (pl.col("h_max") + 1).alias("new_col")).write_parquet(extra / f"{i:04d}.parquet")
    return tmp_path


CONFIGS = [
    {"feature_version": "t", "context": True, "context_columns": ["f1", "h_max"], "neg_per_feed": 3},
    {"feature_version": "t", "context": True, "context_columns": ["f1"], "train_from": "2026-09-17"},
    {"feature_version": "t", "context": False, "pos_feature": True, "pos_inference_value": 3},
]


@pytest.mark.parametrize("cfg", CONFIGS)
def test_lean_load_is_identical_to_the_full_frame(cache, cfg):
    full, lean = load_table("train", cfg, seed=3), load_table("train", cfg, seed=3, lean=True)
    assert lean.features == full.features
    assert np.array_equal(lean.X, full.X, equal_nan=True)
    assert np.array_equal(lean.y, full.y) and np.array_equal(lean.groups, full.groups)
    assert lean.frame.select("feed_id", "item_id").equals(full.frame.select("feed_id", "item_id"))
    assert not set(lean.features) & (set(lean.frame.columns) - {"pos"})


def test_extra_feature_version_adds_only_new_columns(cache):
    cfg = {"feature_version": "t", "context": True, "context_columns": ["new_col"], "extra_feature_versions": ["x"]}
    base = load_table("val", {"feature_version": "t", "context": False})
    table = load_table("val", cfg)
    assert "new_col" in table.features and "new_col_rk" in table.features
    assert table.frame["f1"].equals(base.frame["f1"])  # existing columns come from the main version
    assert np.allclose(table.frame["new_col"].to_numpy(), base.frame["h_max"].to_numpy() + 1)


def test_extra_feature_version_must_exist_for_every_shard(cache):
    (cache / "features" / "x" / "val" / "0001.parquet").unlink()
    with pytest.raises(FileNotFoundError, match="build that feature version"):
        load_table("val", {"feature_version": "t", "context": False, "extra_feature_versions": ["x"]})


def test_lean_keeps_requested_feature_columns(cache):
    cfg = {"feature_version": "t", "context": True, "context_columns": ["f1"], "neg_per_feed": 3}
    table = load_table("train", cfg, seed=3, lean=True, keep_columns=("category_id",))
    assert "category_id" in table.frame.columns and "category_id" in table.features
    assert "f1" not in table.frame.columns  # features stay only in the matrix
    with pytest.raises(ValueError, match="keep_columns missing"):
        load_table("train", cfg, seed=3, lean=True, keep_columns=("no_such_column",))
