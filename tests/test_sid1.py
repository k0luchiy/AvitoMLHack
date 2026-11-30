import json

import numpy as np
import polars as pl
import pytest

from avito_rank.core.config import load_config
from avito_rank.core.paths import REPO_ROOT
from avito_rank.features.item_stats import msk_timestamp
from avito_rank.features.sid import (
    DIM,
    K1,
    K2,
    N_CAT_BUCKETS,
    SID1_COLUMNS,
    SID2_COLUMNS,
    SidTables,
    build_cache,
    build_sid_stats,
    compute_sid_tables,
    encode_sid,
    feed_dm_rk,
    fit_and_save_rq_kmeans,
    fit_rq_kmeans_from_arrays,
    load_sid_artifacts,
    shard_features,
)
from avito_rank.features.tabular import load_table


def _synthetic_artifacts(seed: int = 7, *, global_l2: bool = False, norm_res: bool = False) -> dict:
    rng = np.random.default_rng(seed)
    n = 400
    emb = rng.normal(size=(n, DIM)).astype(np.float32)
    cats = rng.integers(0, 6, size=n, dtype=np.int32)
    return fit_rq_kmeans_from_arrays(
        emb,
        cats,
        normalize_residual=norm_res,
        l2_per_category=not global_l2,
        seed=seed,
        n_init=1,
        max_iter=10,
        backend="numpy",
    )


def test_encode_sid_determinism_and_missing_vectors():
    art = _synthetic_artifacts(seed=11)
    rng = np.random.default_rng(123)
    emb = rng.normal(size=(16, DIM)).astype(np.float32)
    cats = np.array([0, 2, 53, -1, 54, 99, 2, 3, 4, 5, 0, 1, 2, 3, 4, 5], dtype=np.int32)

    p1_a, p2_a = encode_sid(emb, cats, art)
    p1_b, p2_b = encode_sid(emb, cats, art)
    assert np.array_equal(p1_a, p1_b)
    assert np.array_equal(p2_a, p2_b)

    # Permutation invariance: shuffling rows preserves exact code assignment.
    perm = rng.permutation(len(cats))
    p1_perm, p2_perm = encode_sid(emb[perm], cats[perm], art)
    assert np.array_equal(p1_perm, p1_a[perm])
    assert np.array_equal(p2_perm, p2_a[perm])

    # Unknown categories (<0 or >=54) map to bucket 54.
    for idx in (3, 4, 5):
        assert 54 * K1 <= p1_a[idx] < 55 * K1
        assert p1_a[idx] * K2 <= p2_a[idx] < (p1_a[idx] + 1) * K2

    # Zero, NaN, and Inf vectors must return (-1, -1).
    bad_emb = emb[:4].copy()
    bad_emb[0] = 0.0
    bad_emb[1, 0] = np.nan
    bad_emb[2, 5] = np.inf
    bad_cats = cats[:4]
    bp1, bp2 = encode_sid(bad_emb, bad_cats, art)
    assert bp1[:3].tolist() == [-1, -1, -1]
    assert bp2[:3].tolist() == [-1, -1, -1]
    assert bp1[3] == p1_a[3] and bp2[3] == p2_a[3]

    # Global L2 + normalized residuals mode also encodes deterministically.
    art_g = _synthetic_artifacts(seed=11, global_l2=True, norm_res=True)
    gp1, gp2 = encode_sid(emb, cats, art_g)
    gp1_2, gp2_2 = encode_sid(emb, cats, art_g)
    assert np.array_equal(gp1, gp1_2) and np.array_equal(gp2, gp2_2)
    assert (gp1 >= 0).all() and (gp2 >= 0).all()


def test_cold_start_inductive_encoding_and_bayesian_fallback():
    rng = np.random.default_rng(21)
    art = _synthetic_artifacts(seed=21)

    # Train table with embeddings 0..19; cold test candidate uses unseen embedding 20.
    table = rng.normal(size=(21, DIM)).astype(np.float32)
    train_feeds = pl.DataFrame({
        "feed_id": [1, 2],
        "timestamp": [msk_timestamp("2026-09-10"), msk_timestamp("2026-09-11")],
        "category_id": [[2, 2, 3], [2, 3, 3]],
        "item_id": [[10, 11, 12], [13, 14, 15]],
        "item_id__embedding_idx": [[0, 1, 2], [3, 4, 5]],
        "target": [[1, 0, 0], [0, 1, 0]],
        "pos": [[0, 1, 2], [0, 1, 2]],
        "history__item_id": [[100, 101], [102]],
        "history__category_id": [[2, 3], [3]],
        "history__event_type": [[1, 2], [1]],
        "history__item_id__embedding_idx": [[6, 7], [8]],
    })
    tables = compute_sid_tables(train_feeds, table, art)

    # Brand new cold vector (idx=20) never seen in fit_rq_kmeans or compute_sid_tables.
    cold_feed = pl.DataFrame({
        "feed_id": [99],
        "timestamp": [msk_timestamp("2026-09-25")],
        "category_id": [[2, 3]],
        "item_id": [[9991, 9992]],
        "item_id__embedding_idx": [[20, 6]],
        "history__item_id": [[101]],
        "history__category_id": [[3]],
        "history__event_type": [[2]],
        "history__item_id__embedding_idx": [[7]],
    })
    out = shard_features(cold_feed, table, art, tables)
    assert out.columns == ["feed_id", "item_id", *SID1_COLUMNS]
    assert out.height == 2
    p1_cold, p2_cold = encode_sid(table[[20]], np.array([2], dtype=np.int32), art)
    assert p1_cold[0] >= 0 and p2_cold[0] >= 0
    assert 0.0 < out["sid_p1_ctr"][0] < 1.0
    assert 0.0 < out["sid_p2_ctr"][0] < 1.0
    assert 0.0 < out["sid_p1_std"][0] < 0.5
    assert 0.0 < out["sid_p2_std"][0] < 0.5
    assert np.isfinite(out["iqp_cat_max"][0]) and out["iqp_cat_max"][0] > 0.0


def test_sid2_normalisation_rescales_counts_and_adds_history_means():
    rng = np.random.default_rng(41)
    art = _synthetic_artifacts(seed=41)
    table = rng.normal(size=(12, DIM)).astype(np.float32)
    feeds = pl.DataFrame({
        "feed_id": [1],
        "timestamp": [msk_timestamp("2026-09-10")],
        "category_id": [[2, 3]],
        "item_id": [[10, 11]],
        "item_id__embedding_idx": [[0, 1]],
        "target": [[1, 0]],
        "pos": [[0, 1]],
        "history__item_id": [[100, 101]],
        "history__category_id": [[2, 3]],
        "history__event_type": [[1, 2]],
        "history__item_id__embedding_idx": [[2, 3]],
    })
    raw = compute_sid_tables(feeds, table, art, normalize=False)
    norm = compute_sid_tables(feeds, table, art, normalize=True)
    active = raw.p2_logn > 0
    assert active.any()
    assert np.all(norm.p2_logn[active] > raw.p2_logn[active])

    out = shard_features(feeds, table, art, norm, columns=SID2_COLUMNS)
    assert out.columns == ["feed_id", "item_id", *SID2_COLUMNS]
    assert np.isfinite(out["sid_cf_mean"][0]) and out["sid_cf_mean"][0] >= 0.0


def test_temporal_holdout_prevents_future_leakage():
    rng = np.random.default_rng(31)
    art = _synthetic_artifacts(seed=31)
    table = rng.normal(size=(8, DIM)).astype(np.float32)

    # Before 2026-09-15: only category 2 is clicked.
    # On 2026-09-18 (after cutoff): category 5 is clicked heavily with emb 7.
    ts_old = msk_timestamp("2026-09-10")
    ts_new = msk_timestamp("2026-09-18")
    feeds = pl.DataFrame({
        "feed_id": [1, 2],
        "timestamp": [ts_old, ts_new],
        "category_id": [[2, 2], [5, 5]],
        "item_id": [[10, 11], [20, 21]],
        "item_id__embedding_idx": [[0, 1], [7, 7]],
        "target": [[1, 0], [1, 1]],
        "pos": [[0, 5], [0, 1]],
        "history__item_id": [[100], [101]],
        "history__category_id": [[2], [5]],
        "history__event_type": [[1], [3]],
        "history__item_id__embedding_idx": [[2], [6]],
    })

    tables_until = compute_sid_tables(feeds, table, art, until_ts=msk_timestamp("2026-09-15"))
    tables_full = compute_sid_tables(feeds, table, art, until_ts=None)

    _, p2_future = encode_sid(table[[7]], np.array([5], dtype=np.int32), art)
    # In until-table, future emb 7 in category 5 has zero impressions -> NaN pos_mean, logn=0.
    assert np.isnan(tables_until.p2_pos_mean[p2_future[0]])
    assert tables_until.p2_logn[p2_future[0]] == 0.0
    # In full-table, it has 2 impressions -> finite pos_mean, logn = log1p(2).
    assert np.isfinite(tables_full.p2_pos_mean[p2_future[0]])
    assert tables_full.p2_logn[p2_future[0]] == pytest.approx(np.log1p(2.0), rel=1e-5)

    # IQP_cat for (h_cat=5, h_type=3) -> cand_cat=5 is purely uniform 1/55 in until, higher in full.
    assert tables_until.iqp_cat[5, 3, 5] == pytest.approx(1.0 / N_CAT_BUCKETS, rel=1e-6)
    assert tables_full.iqp_cat[5, 3, 5] > tables_until.iqp_cat[5, 3, 5]

    # shard_features with from_ts masks older train feeds to NaN.
    masked = shard_features(feeds, table, art, tables_until, from_ts=msk_timestamp("2026-09-17"))
    assert masked["sid_p2_ctr"][:2].is_nan().all()
    assert masked["sid_p2_ctr"][2:].is_finite().all()


def test_empty_history_and_fp32_dm_rk_no_nan_inf_explosions():
    rng = np.random.default_rng(41)
    art = _synthetic_artifacts(seed=41)
    table = rng.normal(size=(6, DIM)).astype(np.float32)

    train_feeds = pl.DataFrame({
        "feed_id": [1],
        "timestamp": [msk_timestamp("2026-09-10")],
        "category_id": [[2, 3, 4]],
        "item_id": [[10, 11, 12]],
        "item_id__embedding_idx": [[0, 1, 2]],
        "target": [[1, 0, 0]],
        "pos": [[0, 1, 2]],
        "history__item_id": [[100]],
        "history__category_id": [[2]],
        "history__event_type": [[1]],
        "history__item_id__embedding_idx": [[3]],
    })
    tables = compute_sid_tables(train_feeds, table, art)

    # Feed 10: empty history (h_len = 0), all valid candidate vectors -> zero NaN/Inf on all 22 columns!
    # Feed 11: empty history + one missing candidate vector (-1) -> other valid candidates still get clean _dm/_rk!
    eval_feeds = pl.DataFrame({
        "feed_id": [10, 11],
        "timestamp": [msk_timestamp("2026-09-23"), msk_timestamp("2026-09-23")],
        "category_id": [[2, 3, 4], [2, 3, 4]],
        "item_id": [[50, 51, 52], [60, 61, 62]],
        "item_id__embedding_idx": [[0, 1, 2], [0, -1, 2]],
        "history__item_id": pl.Series([[], []], dtype=pl.List(pl.Int32)),
        "history__category_id": pl.Series([[], []], dtype=pl.List(pl.Int8)),
        "history__event_type": pl.Series([[], []], dtype=pl.List(pl.Int8)),
        "history__item_id__embedding_idx": pl.Series([[], []], dtype=pl.List(pl.Int32)),
    })
    out = shard_features(eval_feeds, table, art, tables)
    f10 = out.filter(pl.col("feed_id") == 10)
    for col in SID1_COLUMNS:
        arr = f10[col].to_numpy()
        assert np.isfinite(arr).all(), f"Non-finite values in {col} on empty history: {arr}"

    for col in ("iqp_cat_max", "iqp_cat_mean", "iqp_cat_last",
                "sid_cf_sum", "sid_cf_max", "sid_cf_rec", "sid_same_p1_cnt",
                "sid_cf_sum_dm", "sid_cf_max_dm", "iqp_cat_max_dm"):
        assert np.allclose(f10[col].to_numpy(), 0.0)
    assert np.allclose(f10["iqp_cat_max_rk"].to_numpy(), (3 + 1) / (2 * 3))

    # In feed 11, row 1 has missing emb (-1) so sid_p2_ctr is NaN,
    # while rows 0 and 2 must NOT be poisoned by row 1's NaN in sid_p2_ctr_dm/rk!
    f11 = out.filter(pl.col("feed_id") == 11)
    assert np.isnan(f11["sid_p2_ctr"][1])
    assert np.isnan(f11["sid_p2_ctr_dm"][1]) and np.isnan(f11["sid_p2_ctr_rk"][1])
    assert np.isfinite(f11["sid_p2_ctr_dm"][0]) and np.isfinite(f11["sid_p2_ctr_dm"][2])
    assert np.isfinite(f11["sid_p2_ctr_rk"][0]) and np.isfinite(f11["sid_p2_ctr_rk"][2])

    # Direct feed_dm_rk tie-breaking & NaN test.
    dm, rk = feed_dm_rk(np.array([2.0, np.nan, 4.0, 2.0], dtype=np.float32))
    assert np.isnan(dm[1]) and np.isnan(rk[1])
    assert dm[[0, 2, 3]].tolist() == pytest.approx([-2.0 / 3.0, 4.0 / 3.0, -2.0 / 3.0], abs=1e-5)
    assert rk[[0, 2, 3]].tolist() == pytest.approx([0.5, 1.0, 0.5], abs=1e-6)


def test_sid_tables_parquet_roundtrip(tmp_path):
    rng = np.random.default_rng(51)
    art = _synthetic_artifacts(seed=51)
    table = rng.normal(size=(12, DIM)).astype(np.float32)
    feeds = pl.DataFrame({
        "feed_id": [1, 2],
        "timestamp": [msk_timestamp("2026-09-10"), msk_timestamp("2026-09-11")],
        "category_id": [[2, 3], [4, 5]],
        "item_id": [[10, 11], [12, 13]],
        "item_id__embedding_idx": [[0, 1], [2, 3]],
        "target": [[1, 0], [0, 1]],
        "pos": [[0, 12], [5, 2]],
        "history__item_id": [[100, 101], [102]],
        "history__category_id": [[2, 3], [4]],
        "history__event_type": [[1, 2], [3]],
        "history__item_id__embedding_idx": [[4, 5], [6]],
    })
    orig = compute_sid_tables(feeds, table, art)
    pq_path = tmp_path / "sid1_full.parquet"
    orig.to_parquet(pq_path)
    loaded = SidTables.from_parquet(pq_path)

    np.testing.assert_allclose(loaded.p1_ctr, orig.p1_ctr, atol=1e-6)
    np.testing.assert_allclose(loaded.p1_std, orig.p1_std, atol=1e-6)
    np.testing.assert_allclose(loaded.p2_ctr, orig.p2_ctr, atol=1e-6)
    np.testing.assert_allclose(loaded.p2_std, orig.p2_std, atol=1e-6)
    np.testing.assert_allclose(loaded.p2_pos_mean, orig.p2_pos_mean, equal_nan=True, atol=1e-6)
    np.testing.assert_allclose(loaded.p2_top10, orig.p2_top10, equal_nan=True, atol=1e-6)
    np.testing.assert_allclose(loaded.p2_logn, orig.p2_logn, atol=1e-6)
    np.testing.assert_allclose(loaded.iqp_cat, orig.iqp_cat, atol=1e-6)
    np.testing.assert_allclose(loaded.iqp_p1, orig.iqp_p1, atol=1e-6)


def test_end_to_end_pipeline_and_loaders(tmp_path, monkeypatch):
    from avito_rank.loaders.embeddings import load_embeddings
    from avito_rank.nn import data as nn_data
    from test_nn_ranker import write_split

    monkeypatch.setenv("AVITO_DATA_DIR", str(tmp_path / "competition"))
    monkeypatch.setenv("AVITO_WORK_DIR", str(tmp_path / "work"))
    load_embeddings.cache_clear()

    write_split(tmp_path / "competition", "train", feeds=6, seed=3)
    write_split(tmp_path / "competition", "val", feeds=4, seed=9)
    # Give train feeds timestamps both before until (2026-09-10) and >= train_from (2026-09-18), plus pos.
    for train_path in sorted((tmp_path / "competition" / "train" / "impressions").glob("*.parquet")):
        tr = pl.read_parquet(train_path)
        ts_vals = [msk_timestamp("2026-09-10") if i % 2 == 0 else msk_timestamp("2026-09-18") for i in range(tr.height)]
        pos_vals = [list(range(len(x))) for x in tr["item_id"].to_list()]
        tr = tr.with_columns(
            pl.Series("timestamp", ts_vals, dtype=pl.Int32),
            pl.Series("pos", pos_vals, dtype=pl.List(pl.Int16)),
        )
        tr.write_parquet(train_path)

    # Fit artifacts from train shards directly & build stats + cache (1 worker so memmap stays fast in test).
    art_path = fit_and_save_rq_kmeans(
        out_path=tmp_path / "work" / "artifacts" / "rq_kmeans_sid1.npz",
        max_items=200,
        per_cat_target=50,
        seed=42,
        n_init=1,
        max_iter=8,
        backend="numpy",
    )
    loaded_art = load_sid_artifacts(art_path)
    assert loaded_art["centroids_l1"].shape == (N_CAT_BUCKETS, K1, DIM)

    out_until, out_full = build_sid_stats(until="2026-09-15", version="sid1", artifacts_path=art_path)
    assert out_until.exists() and out_full.exists()

    build_cache(
        version="sid1",
        until="2026-09-15",
        train_from="2026-09-17",
        splits=("val", "train"),
        workers=1,
        artifacts_path=art_path,
    )

    # Create minimal v1 caches to test tabular.load_table integration.
    for split in ("train", "val"):
        v1_dir = tmp_path / "work" / "features" / "v1" / split
        v1_dir.mkdir(parents=True, exist_ok=True)
        for idx, raw_path in enumerate(sorted((tmp_path / "competition" / split / "impressions").glob("*.parquet"))):
            raw = pl.read_parquet(raw_path)
            cols = ["feed_id", "timestamp", "user_id", "item_id", "category_id", "f1"]
            cols += ["target", "pos"] if split == "train" else ["target"]
            raw.select(cols).explode(
                ["item_id", "category_id", "f1"] + (["target", "pos"] if split == "train" else ["target"])
            ).write_parquet(v1_dir / f"{idx:04d}.parquet")

    # tabular.load_table must enforce train_from >= 2026-09-17 for sid1.
    with pytest.raises(ValueError, match="sid1"):
        load_table("train", {"feature_version": "v1", "extra_feature_versions": ["sid1"], "context": False})

    tab_cfg = {
        "feature_version": "v1",
        "extra_feature_versions": ["sid1"],
        "train_from": "2026-09-17",
        "context": False,
    }
    tr_tab = load_table("train", tab_cfg, lean=True)
    va_tab = load_table("val", tab_cfg)
    assert tr_tab.features == va_tab.features
    for col in SID1_COLUMNS:
        assert col in tr_tab.features

    # nn.data.read_feeds integration + holdout validation.
    val_paths = sorted((tmp_path / "competition" / "val" / "impressions").glob("*.parquet"))
    block = nn_data.read_feeds(
        val_paths, "val", data_cfg=tab_cfg, tabular_columns=["sid_p2_ctr", "iqp_cat_max", "sid_cf_sum_rk"]
    )
    assert block.tabular is not None and block.tabular.shape[1] == 3
    with pytest.raises(ValueError, match="train_from"):
        nn_data.validate_tabular_config(
            {"feature_version": "v1", "extra_feature_versions": ["sid1"], "train_from": "2026-09-16"},
            ["sid_p2_ctr"],
            split="train",
        )
    load_embeddings.cache_clear()


def test_experiment_config_sid1():
    cfg = load_config(REPO_ROOT / "configs" / "E-20261130-lgb-covis-sid1" / "config.py")
    assert cfg.experiment.id == "E-20261130-lgb-covis-sid1"
    assert cfg.experiment.hypothesis == "H-079"
    assert cfg.experiment.baseline == "E-20261124-lgb-covis-full"
    assert list(cfg.data.extra_feature_versions) == ["cf1", "sid1"]
    assert cfg.data.train_files == 0
    assert cfg.data.train_from == "2026-09-17"
    assert json.loads(json.dumps(cfg.to_dict()))["experiment"]["id"] == "E-20261130-lgb-covis-sid1"
