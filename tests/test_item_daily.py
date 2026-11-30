"""H-067 item-daily features: holdout cache and load_table validation."""
import json

import polars as pl
import pytest

from avito_rank.core.paths import feature_dir, work_dir
from avito_rank.features.item_daily import COLUMNS, build_cache, build_item_daily
from avito_rank.features.tabular import load_table


def test_item_daily_cache_and_holdout(tmp_path, monkeypatch):
    from test_nn_ranker import write_split

    monkeypatch.setenv("AVITO_DATA_DIR", str(tmp_path / "competition"))
    monkeypatch.setenv("AVITO_WORK_DIR", str(tmp_path / "work"))
    write_split(tmp_path / "competition", "train", 8, 31)
    write_split(tmp_path / "competition", "val", 4, 32)

    from avito_rank.features.builder import build_features

    build_features("val", "v1", [], 0, 2)
    build_features("train", "v1", [], 8, 2)
    build_item_daily("2026-09-15")
    root = build_cache("itd1", "2026-09-15", "2026-09-17", ("train", "val"), 2)
    assert root == work_dir() / "features" / "itd1"
    manifest = json.loads((feature_dir("itd1", "train") / "_manifest.json").read_text())
    assert manifest["kind"] == "itd1" and manifest["train_from"] == "2026-09-17"
    shard = pl.read_parquet(feature_dir("itd1", "val") / "0000.parquet")
    assert all(c in shard.columns for c in COLUMNS)

    cfg = {"feature_version": "v1", "extra_feature_versions": ["itd1"],
           "train_from": "2026-09-17", "context": False}
    table = load_table("val", cfg)
    assert all(c in table.frame.columns for c in COLUMNS)
    values = table.frame.select(COLUMNS).to_numpy()
    assert values.shape[0] == table.frame.height

    bad = {**cfg, "train_from": "2026-09-10"}
    with pytest.raises(ValueError, match="item dynamics features"):
        load_table("train", bad)


def test_item_daily_holdout_filters_rows_not_files(tmp_path):
    from avito_rank.features.item_daily import compute_daily
    from avito_rank.features.item_stats import msk_timestamp

    cutoff = msk_timestamp("2026-09-15")
    d3, d2, d1, d0 = cutoff - 3 * 86400, cutoff - 2 * 86400, cutoff - 86400, cutoff

    def feed(ts, items, targets):
        return {"timestamp": ts, "item_id": items, "target": targets}

    pl.DataFrame([
        feed(d3, [1, 1], [1, 0]),
        feed(d2, [1, 2], [1, 1]),
    ]).write_parquet(tmp_path / "a.parquet")
    pl.DataFrame([
        feed(d1, [1, 2], [0, 1]),
        feed(d0, [3, 3], [1, 0]),
        feed(d3, [4], [1]),
    ]).write_parquet(tmp_path / "b.parquet")

    files = [tmp_path / "a.parquet", tmp_path / "b.parquet"]
    until = compute_daily(files, cutoff)
    full = compute_daily(files)
    until_items = set(until["item_id"].to_list())
    full_items = set(full["item_id"].to_list())
    assert 3 not in until_items and 3 in full_items
    assert 4 in until_items and 4 in full_items
    row = until.filter(pl.col("item_id") == 1).row(0, named=True)
    assert row["itd1_days"] == 3
    assert row["itd1_last"] == 0  # window end is d1, item 1 is active on d1
    assert int(full["itd1_days"].max()) <= 4
    assert not until.equals(full)
