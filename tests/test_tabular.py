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


def test_pos_feature_uses_real_pos_in_train_and_constant_elsewhere(cache):
    cfg = {"feature_version": "t", "context": False, "pos_feature": True, "pos_inference_value": 4}
    train, val = load_table("train", cfg), load_table("val", cfg)
    assert train.features == val.features and "pos" in train.features
    assert train.frame["pos"].to_list() == [0, 5, 9, 2, 3]
    assert val.frame["pos"].unique().to_list() == [4]
