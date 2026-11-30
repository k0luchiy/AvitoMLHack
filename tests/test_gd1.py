import json

import numpy as np
import polars as pl
import pytest

from avito_rank.features.gd1 import (_aggregate, build_e0, build_e1, build_emb_map, diffuse,
                                    gd1_train_from, shard_features)
from avito_rank.features.item_stats import msk_timestamp


def test_diffuse_matches_manual():
    items = np.array([10, 11, 12, 13])
    e0 = np.array([[1, 0], [0, 1], [1, 1], [1, -1]], np.float32)
    pairs = pl.DataFrame({
        "user_id": [1, 1, 2, 2, 3, 3],
        "item_id": [10, 11, 11, 12, 12, 13],
        "first_ts": [1] * 6,
    })
    degrees = pl.DataFrame({"user_id": [1, 2, 3], "deg": [2, 2, 2]})
    e1 = diffuse(pairs, degrees, e0, items)
    expected = np.array([[0.5, 0.5], [0.5, 0.75], [0.75, 0.5], [1.0, 0.0]], np.float32)
    np.testing.assert_allclose(e1, expected, atol=1e-6)


def test_diffuse_until_drops_later_pairs():
    items = np.array([10, 11, 12, 13])
    e0 = np.array([[1, 0], [0, 1], [1, 1], [1, -1]], np.float32)
    pairs = pl.DataFrame({
        "user_id": [1, 1, 2, 2, 3, 3],
        "item_id": [10, 11, 11, 12, 12, 13],
        "first_ts": [1, 1, 1, 1, 1, 10],
    })
    degrees = pl.DataFrame({"user_id": [1, 2, 3], "deg": [2, 2, 1]})
    e1 = diffuse(pairs, degrees, e0, items, until_ts=5)
    np.testing.assert_allclose(e1[3], [0.0, 0.0], atol=1e-6)
    np.testing.assert_allclose(e1[2], [5 / 6, 1.0], atol=1e-6)


def test_aggregate_top5_ignores_invalid_nans():
    sim = np.array([[1.0, 0.9, 0.8, np.nan, np.nan]], np.float32)
    valid = np.array([[True, True, True, False, False]])
    maximum, mean, top5 = _aggregate(sim, valid)
    assert maximum[0] == pytest.approx(1.0)
    assert mean[0] == pytest.approx(0.9)
    assert top5[0] == pytest.approx(0.9)
    empty_max, empty_mean, empty_top = _aggregate(sim, np.zeros_like(valid))
    assert np.isnan(empty_max[0]) and np.isnan(empty_mean[0]) and np.isnan(empty_top[0])


def test_shard_features_handles_missing_and_holdout():
    table = np.array([[1, 0], [0, 1], [1, 0], [0, 1]], np.float32)
    e1 = table.copy()
    items = np.array([10, 11, 12, 13])
    feeds = pl.DataFrame({
        "feed_id": [1], "timestamp": [100], "user_id": [7],
        "item_id": [[10, 11]], "item_id__embedding_idx": [[0, 1]],
        "history__item_id": [[12, 13]], "history__item_id__embedding_idx": [[2, -1]],
        "user_embedding": [[1.0, 0.0]],
    })
    out = shard_features(feeds, table, e1, items)
    assert out.height == 2
    assert out["gd1_ch_max"].to_list() == pytest.approx([1.0, 1.0])
    assert out["gd1_ch_mean"].to_list() == pytest.approx([0.5, 0.5])
    assert out["gd1_cc_max"].to_list() == pytest.approx([1.0, 1.0])
    assert out["gd1_cu_cos"].to_list() == pytest.approx([1.0, 0.0])
    assert out["gd1_shift_norm"].to_list() == pytest.approx([0.0, 0.0])
    held = shard_features(feeds, table, e1, items, from_ts=200)
    assert held["gd1_ch_max"].is_nan().all()


def test_emb_map_is_unique_and_rejects_conflicts(tmp_path):
    path = tmp_path / "raw.parquet"
    pl.DataFrame({"item_id": [[10, 11, 12]], "item_id__embedding_idx": [[5, 6, -1]]}).write_parquet(path)
    out = build_emb_map([path], np.array([10, 11, 12]), tmp_path / "map.parquet", workers=1)
    mapping = pl.read_parquet(out).sort("item_id")
    assert mapping["item_id"].to_list() == [10, 11]
    assert mapping["idx"].to_list() == [5, 6]

    conflict = tmp_path / "conflict.parquet"
    pl.DataFrame({"item_id": [[10], [10]], "item_id__embedding_idx": [[5], [7]]}).write_parquet(conflict)
    with pytest.raises(ValueError, match="several train embedding rows"):
        build_emb_map([conflict], np.array([10]), tmp_path / "bad.parquet", workers=1)


def test_build_e1_writes_both_time_checkpoints(tmp_path):
    items = np.array([10, 11, 12, 13])
    np.save(tmp_path / "items.npy", items)
    e0 = np.array([[1, 0], [0, 1], [1, 1], [1, -1]], np.float32)
    np.save(tmp_path / "E0.npy", e0.astype(np.float16))
    old, new = msk_timestamp("2026-09-10"), msk_timestamp("2026-09-16")
    pl.DataFrame({
        "user_id": [1, 1, 2, 2, 3, 3], "item_id": [10, 11, 11, 12, 12, 13],
        "first_ts": [old, old, old, old, old, new],
    }).write_parquet(tmp_path / "pairs.parquet")
    pl.DataFrame({"user_id": [1, 2, 3], "deg_full": [2, 2, 2], "deg_until": [2, 2, 1]}) \
        .write_parquet(tmp_path / "degrees.parquet")
    build_e1(tmp_path, "2026-09-15")
    until = np.load(tmp_path / "E1_until.npy")
    full = np.load(tmp_path / "E1_full.npy")
    assert until.shape == full.shape == (4, 2)
    np.testing.assert_allclose(until[3], [0.0, 0.0], atol=1e-6)
    assert np.abs(full[3]).sum() > 0
    assert json.loads((tmp_path / "_params.json").read_text())["kind"] == "gd1"


def test_build_e0_aligns_and_zero_fills(tmp_path):
    items = np.array([10, 11, 12])
    np.save(tmp_path / "items.npy", items)
    pl.DataFrame({"item_id": [10, 12], "idx": [5, 7]}).write_parquet(tmp_path / "map.parquet")
    table = np.arange(10 * 4, dtype=np.int8).reshape(10, 4)
    build_e0(tmp_path / "map.parquet", tmp_path / "items.npy", tmp_path / "E0.npy",
             dim=4, table=table)
    e0 = np.load(tmp_path / "E0.npy")
    assert e0.shape == (3, 4) and e0.dtype == np.float16
    np.testing.assert_array_equal(e0[0], table[5].astype(np.float16))
    np.testing.assert_array_equal(e0[1], np.zeros(4, np.float16))
    np.testing.assert_array_equal(e0[2], table[7].astype(np.float16))


def test_gd1_train_from_reads_manifest(tmp_path, monkeypatch):
    monkeypatch.setenv("AVITO_WORK_DIR", str(tmp_path))
    folder = tmp_path / "features" / "gd1" / "train"
    folder.mkdir(parents=True)
    (folder / "_manifest.json").write_text(json.dumps({"kind": "gd1", "train_from": "2026-09-17"}))
    assert gd1_train_from("gd1") == "2026-09-17"
    other = tmp_path / "features" / "cf1" / "train"
    other.mkdir(parents=True)
    (other / "_manifest.json").write_text(json.dumps({"kind": "covis", "train_from": "2026-09-17"}))
    assert gd1_train_from("cf1") is None


def test_nn_data_loads_gd1_via_extra_feature_versions_and_checks_holdout(tmp_path, monkeypatch):
    from avito_rank.loaders.embeddings import load_embeddings
    from avito_rank.nn import data as nn_data
    from test_nn_ranker import write_split

    monkeypatch.setenv("AVITO_DATA_DIR", str(tmp_path / "competition"))
    monkeypatch.setenv("AVITO_WORK_DIR", str(tmp_path / "work"))
    load_embeddings.cache_clear()
    write_split(tmp_path / "competition", "val", feeds=4, seed=9)
    paths = sorted((tmp_path / "competition" / "val" / "impressions").glob("*.parquet"))

    # Write gd1 train manifest (holdout from 2026-09-17) and val cache shards.
    gd1_train = tmp_path / "work" / "features" / "gd1" / "train"
    gd1_train.mkdir(parents=True)
    (gd1_train / "_manifest.json").write_text(json.dumps({"kind": "gd1", "train_from": "2026-09-17"}))
    gd1_val = tmp_path / "work" / "features" / "gd1" / "val"
    gd1_val.mkdir(parents=True)
    expected = []
    for i, path in enumerate(paths):
        raw = pl.read_parquet(path).select("feed_id", "item_id").explode("item_id")
        raw = raw.with_columns((pl.col("item_id").cast(pl.Float32) / 500).alias("gd1_ch_max"))
        expected.extend(raw["gd1_ch_max"].to_list())
        raw.reverse().write_parquet(gd1_val / f"{i:04d}.parquet")

    data_cfg = {"feature_version": "v1", "extra_feature_versions": ["gd1"], "train_from": "2026-09-17"}
    block = nn_data.read_feeds(paths, "val", data_cfg=data_cfg, tabular_columns=["gd1_ch_max", "gd1_ch_max_rk"])
    assert block.tabular is not None and block.tabular.shape[1] == 2
    np.testing.assert_allclose(block.tabular[:, 0], expected)

    with pytest.raises(ValueError, match="train_from"):
        nn_data.validate_tabular_config(
            {"feature_version": "v1", "extra_feature_versions": ["gd1"], "train_from": "2026-09-16"},
            ["gd1_ch_max"],
            split="train",
        )
    with pytest.raises(ValueError, match="kind='gd1'"):
        nn_data.validate_tabular_config({"feature_version": "v1", "extra_feature_versions": []}, ["gd1_ch_max"])
    load_embeddings.cache_clear()
