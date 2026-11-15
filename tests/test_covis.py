import json

import numpy as np
import polars as pl
import pytest

from avito_rank.features.covis import CoVis, build_cache
from avito_rank.features.item_stats import msk_timestamp
from avito_rank.features.tabular import load_table


def test_features_sum_max_recency_and_self_exclusion():
    # u1 {10, 20} deg 2, u2 {10, 20, 30} deg 4, u3 {30} deg 1
    covis = CoVis([1, 1, 2, 2, 2, 3], [10, 20, 10, 20, 30, 30], [3, 1, 2], [1, 2, 4])
    scale = 1e6 / 3
    f = covis.features([10, 30, 99], [20, 30, 20, 0], user_id=1)
    # candidate 10: u1 is the row's own user (excluded), u2 adds 1/4 to both history items
    assert f["cf_sum"][0] == pytest.approx(0.5 * scale)
    assert f["cf_max"][0] == pytest.approx(0.25 * scale)
    assert f["cf_rec"][0] == pytest.approx(0.25 * (1 + 0.98) * scale)
    assert f["cf_nh"][0] == 2 and f["cf_own"][0] == 1
    # candidate 30: not in u1's history, so nothing to exclude; (30, 30) also gets u3
    assert f["cf_sum"][1] == pytest.approx(1.5 * scale) and f["cf_own"][1] == 0
    assert all(f[c][2] == 0 for c in f)  # unknown item


def test_unknown_or_anonymous_user_excludes_nobody():
    covis = CoVis([1, 1], [10, 20], [1], [2])
    for user in (0, 42):
        f = covis.features([10], [20], user_id=user)
        assert f["cf_sum"][0] == pytest.approx(0.5 * 1e6) and f["cf_own"][0] == 0
    assert covis.features([10], [20], user_id=1)["cf_sum"][0] == 0  # only neighbour is the user itself


def _raw(folder, feeds):
    folder.mkdir(parents=True)
    schema = {"feed_id": pl.Int32, "timestamp": pl.Int32, "user_id": pl.Int32,
              "item_id": pl.List(pl.Int32), "history__item_id": pl.List(pl.Int32)}
    pl.DataFrame(feeds, schema=schema, orient="row").write_parquet(folder / "part-0.parquet")


@pytest.fixture
def built(tmp_path, monkeypatch):
    monkeypatch.setenv("AVITO_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("AVITO_WORK_DIR", str(tmp_path / "work"))
    d = {day: msk_timestamp(f"2026-09-{day}") + 3600 for day in (10, 12, 16, 18, 19, 23, 27)}
    _raw(tmp_path / "data" / "train" / "impressions", [
        (1, d[10], 5, [7], [1, 2]),
        (2, d[10], 6, [7], [1, 3]),
        (3, d[12], 6, [8, 9], [1]),        # before train_from: NaN
        (4, d[16], 6, [7], [1, 4]),        # pair (6, 4) is after `until`: not for train rows
        (5, d[18], 5, [3, 4], [1]),        # the train row; user 5 clicks 3 here ...
        (6, d[19], 5, [7], [3, 1]),        # ... so 3 enters the history of the user's next feed
    ])
    _raw(tmp_path / "data" / "val" / "impressions", [(10, d[23], 7, [3, 4], [1])])
    _raw(tmp_path / "data" / "test" / "impressions", [(20, d[27], 5, [3, 4], [1])])
    build_cache("cf", "2026-09-15", "2026-09-17", train_files=1, workers=1)
    return tmp_path / "work" / "features" / "cf"


def test_cache_holdout_never_sees_later_feeds(built):
    train = pl.read_parquet(built / "train" / "0000.parquet")
    assert train.height == 8
    assert train.filter(pl.col("feed_id") < 5)["cf_sum"].is_nan().all()
    row = train.filter(pl.col("feed_id") == 5).sort("item_id")
    # until matrix: users 5 {1, 2} and 6 {1, 3}, both deg 2; user 5's own pairs are excluded
    assert row["cf_sum"].to_list() == pytest.approx([0.5 * 1e6 / 2, 0.0])
    assert row["cf_own"].to_list() == [0.0, 0.0]  # (5, 3) only appears after the row: label leak if used


def test_cache_val_and_test_use_all_train(built):
    val = pl.read_parquet(built / "val" / "0000.parquet").sort("item_id")
    # full matrix: user 5 {1, 2, 3} deg 2, user 6 {1, 3, 4} deg 2; user 7 has no train history
    assert val["cf_sum"].to_list() == pytest.approx([1e6 / 2, 0.5 * 1e6 / 2])
    test = pl.read_parquet(built / "test" / "0000.parquet").sort("item_id")
    assert test["cf_own"].to_list() == [1.0, 0.0]  # user 5's own older history has 3
    assert test["cf_sum"].to_list() == pytest.approx([0.5 * 1e6 / 2, 0.5 * 1e6 / 2])  # own user excluded
    manifest = json.loads((built / "val" / "_manifest.json").read_text())
    assert manifest["kind"] == "covis" and manifest["until"] == "2026-09-15"


def test_loader_rejects_train_rows_without_covis(built, tmp_path):
    work = tmp_path / "work" / "features" / "v"
    for split in ("train",):
        (work / split).mkdir(parents=True)
        rows = pl.read_parquet(built / split / "0000.parquet").select("feed_id", "item_id")
        rows.with_columns(pl.lit(1, pl.Int64).alias("timestamp"), pl.lit(np.float32(0.1)).alias("f1"),
                          pl.lit(0, pl.Int8).alias("target")).write_parquet(work / split / "0000.parquet")
    cfg = {"feature_version": "v", "extra_feature_versions": ["cf"], "context": False, "train_from": "2026-09-16"}
    with pytest.raises(ValueError, match="co-visitation"):
        load_table("train", cfg)


def test_aged_eval_version_gives_val_only_pairs_before_until(built):
    aged = built.parent / "cf-aged"
    build_cache("cf-aged", "2026-09-15", "2026-09-17", train_files=1, splits=("val", "test"), workers=1,
                aged_eval=True, pairs_version="cf")
    val = pl.read_parquet(aged / "val" / "0000.parquet").sort("item_id")
    # until matrix: users 5 {1, 2} and 6 {1, 3}; pairs (5, 3) and (6, 4) appear after 15.09
    assert val["cf_sum"].to_list() == pytest.approx([0.5 * 1e6 / 2, 0.0])
    assert json.loads((aged / "val" / "_manifest.json").read_text())["aged_eval"] is True
    with pytest.raises(ValueError, match="val/test only"):
        build_cache("cf-aged2", "2026-09-15", "2026-09-17", train_files=1, aged_eval=True, pairs_version="cf")


def test_extending_train_shards_keeps_built_shards_and_matches_a_fresh_build(tmp_path, monkeypatch):
    d = {day: msk_timestamp(f"2026-09-{day}") + 3600 for day in (10, 11, 18, 23, 27)}
    shards = [
        [(1, d[10], 5, [7], [1, 2]), (2, d[18], 5, [3], [1])],
        # item 9 is looked up only for a window row of this shard; user 8 links it to 3
        [(3, d[11], 6, [7], [1, 3, 9]), (5, d[11], 8, [7], [9, 3]), (4, d[18], 6, [9, 2], [3])],
    ]
    val = [(10, d[23], 7, [3], [1])]
    test = [(20, d[27], 8, [2], [1])]

    def make(root):
        for i, feeds in enumerate(shards):
            folder = root / "data" / "train" / "impressions"
            folder.mkdir(parents=True, exist_ok=True)
            schema = {"feed_id": pl.Int32, "timestamp": pl.Int32, "user_id": pl.Int32,
                      "item_id": pl.List(pl.Int32), "history__item_id": pl.List(pl.Int32)}
            pl.DataFrame(feeds, schema=schema, orient="row").write_parquet(folder / f"part-{i}.parquet")
        _raw(root / "data" / "val" / "impressions", val)
        _raw(root / "data" / "test" / "impressions", test)

    for name in ("grow", "fresh"):
        make(tmp_path / name)
    monkeypatch.setenv("AVITO_DATA_DIR", str(tmp_path / "grow" / "data"))
    monkeypatch.setenv("AVITO_WORK_DIR", str(tmp_path / "grow" / "work"))
    build_cache("cf", "2026-09-15", "2026-09-17", train_files=1, workers=1)
    first = pl.read_parquet(tmp_path / "grow/work/features/cf/train/0000.parquet")
    build_cache("cf", "2026-09-15", "2026-09-17", train_files=2, workers=1)
    grown = [pl.read_parquet(tmp_path / f"grow/work/features/cf/train/{i:04d}.parquet") for i in (0, 1)]
    assert grown[0].equals(first)
    monkeypatch.setenv("AVITO_DATA_DIR", str(tmp_path / "fresh" / "data"))
    monkeypatch.setenv("AVITO_WORK_DIR", str(tmp_path / "fresh" / "work"))
    build_cache("cf", "2026-09-15", "2026-09-17", train_files=2, workers=1)
    for i in (0, 1):
        assert grown[i].equals(pl.read_parquet(tmp_path / f"fresh/work/features/cf/train/{i:04d}.parquet"))
    assert grown[1].filter(pl.col("item_id") == 9)["cf_sum"].item() > 0  # needs the rebuilt pair table
    assert json.loads((tmp_path / "grow/work/covis/cf/_params.json").read_text())["train_files"] == 2
