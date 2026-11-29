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
