"""Unit and end-to-end tests for pairwise Solo residual error correction (H-087)."""
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import polars as pl
import pytest

torch = pytest.importorskip("torch")

from avito_rank.core.config import Config  # noqa: E402
from avito_rank.features.item_stats import msk_timestamp  # noqa: E402
from avito_rank.loaders.embeddings import load_embeddings  # noqa: E402
from avito_rank.training import train  # noqa: E402
from avito_rank.training.residual import (  # noqa: E402
    _build_error_pairs,
    _compute_rank_gap,
    _extract_feed_history_features,
    _feed_zscore,
    residual_config,
    residual_feature_names,
)

N_ITEMS = 160


def _write_synthetic_split(root: Path, split: str, feeds_spec: list[dict], seed: int, with_target: bool = True) -> None:
    rng = np.random.default_rng(seed)
    items = rng.normal(size=(N_ITEMS, 128))
    table = np.clip(np.round(items / np.abs(items).max() * 127), -127, 127).astype(np.int8)
    folder = root / split
    (folder / "impressions").mkdir(parents=True)
    (folder / "item_embeddings").mkdir()
    mm = np.memmap(folder / "item_embeddings" / "data.memmap", mode="w+", dtype=np.int8, shape=table.shape)
    mm[:] = table
    mm.flush()
    (folder / "item_embeddings" / "data.meta").write_text(
        json.dumps({"dtype": "int8", "shape": list(table.shape), "order": "C"})
    )

    rows = []
    for idx, spec in enumerate(feeds_spec):
        n = spec["size"]
        taste = rng.normal(size=128)
        cand = rng.choice(N_ITEMS, n, replace=False)
        rel = items[cand] @ taste
        # Force one positive near the bottom and one near the top for long feeds to guarantee missed positives.
        target = np.zeros(n, dtype=np.int8)
        target[int(np.argmin(rel))] = 1
        target[int(np.argmax(rel))] = 1
        emb_idx = cand.astype(np.int32)
        if n > 20:
            emb_idx[-1] = -1  # exercise missing candidate embedding path
        h = spec.get("hist", 12)
        hist = np.argsort(-(items @ taste))[:h] if h else np.array([], dtype=np.int64)
        h_idx = hist.astype(np.int32)
        if h >= 4:
            h_idx[2] = -1  # exercise missing history embedding slot
        row = {
            "feed_id": spec["feed_id"],
            "timestamp": spec["timestamp"],
            "user_id": spec["user_id"],
            "category_id": rng.integers(1, 10, n).astype(np.int8).tolist(),
            **{f"f{i}": rng.random(n).astype(np.float32).tolist() for i in range(1, 6)},
            "item_id__embedding_idx": emb_idx.tolist(),
            "item_id": (cand + 1000).astype(np.int32).tolist(),
            "user_embedding": np.clip(taste * 40, -127, 127).astype(np.int8).tolist(),
            "history__item_id": (hist + 1000).astype(np.int32).tolist(),
            "history__category_id": rng.integers(1, 10, h).astype(np.int8).tolist(),
            "history__event_type": rng.integers(1, 11, h).astype(np.int8).tolist(),
            "history__event_source": rng.integers(0, 6, h).astype(np.int8).tolist(),
            "history__item_id__embedding_idx": h_idx.tolist(),
        }
        if with_target:
            row["target"] = target.tolist()
        rows.append(row)

    frame = pl.DataFrame(rows, schema_overrides={
        "category_id": pl.List(pl.Int8),
        "user_embedding": pl.List(pl.Int8),
        "history__category_id": pl.List(pl.Int8),
        "history__event_type": pl.List(pl.Int8),
        "history__event_source": pl.List(pl.Int8),
        **({"target": pl.List(pl.Int8)} if with_target else {}),
    })
    frame.write_parquet(folder / "impressions" / "0000.parquet")


def _write_v1_cache(data_root: Path, work_root: Path, split: str) -> None:
    src = pl.read_parquet(data_root / split / "impressions" / "0000.parquet")
    cols = ["feed_id", "timestamp", "user_id", "item_id", "category_id", "f1", "f2", "f3", "f4", "f5"]
    if "target" in src.columns:
        cols.append("target")
    exploded = src.select(cols).explode(["item_id", "category_id", "f1", "f2", "f3", "f4", "f5",
                                          *(["target"] if "target" in src.columns else [])])
    exploded = exploded.with_columns(
        pl.col("f1").alias("cos"),
        pl.col("f2").alias("dot"),
        pl.col("f3").alias("h_max"),
        pl.col("f4").alias("h_max8"),
        pl.col("f5").alias("h_wmean"),
        pl.lit(1.0, dtype=pl.Float32).alias("h_top5"),
        pl.lit(0.5, dtype=pl.Float32).alias("h_centroid"),
        pl.lit(0.5, dtype=pl.Float32).alias("h_centroid16"),
        pl.lit(0.2, dtype=pl.Float32).alias("h_mean"),
        pl.lit(0.1, dtype=pl.Float32).alias("cat_frac"),
        pl.lit(1.0, dtype=pl.Float32).alias("cat_wcnt"),
        pl.lit(0.0, dtype=pl.Float32).alias("cc_mean"),
        pl.lit(0.0, dtype=pl.Float32).alias("h_max_t1"),
        pl.lit(0.0, dtype=pl.Float32).alias("h_max_t2"),
        pl.lit(0.0, dtype=pl.Float32).alias("h_max_t3"),
        pl.lit(0.0, dtype=pl.Float32).alias("h_argmax_src"),
        pl.lit(0.0, dtype=pl.Float32).alias("h_max_s0"),
    )
    out = work_root / "features" / "v1" / split
    out.mkdir(parents=True, exist_ok=True)
    exploded.write_parquet(out / "0000.parquet")


def test_residual_config_validation_and_feature_names():
    cfg = Config({"residual": {"solo_run": "s", "stage2_run": "st", "train_from": "2026-09-17", "train_until": "2026-09-20"}})
    params = residual_config(cfg)
    assert params["residual_weight"] == 0.10 and params["fold_count"] == 5

    assert len(residual_feature_names(8, False, False)) == 17
    assert len(residual_feature_names(8, True, False)) == 25
    assert residual_feature_names(8, True, True)[-1] == "rank_gap"

    with pytest.raises(ValueError, match="unknown keys"):
        residual_config(Config({"residual": {"bad_key": 1}}))
    with pytest.raises(ValueError, match="train_until"):
        residual_config(Config({"residual": {"train_from": "2026-09-20", "train_until": "2026-09-17"}}))
    with pytest.raises(ValueError, match="feed size"):
        residual_config(Config({"residual": {"min_feed_size": 200, "max_feed_size": 100}}))


def test_extract_feed_history_features_tiebreak_and_masking():
    table = np.zeros((5, 128), dtype=np.float32)
    table[0, 0] = 10.0  # cand 0
    table[1, 0] = 10.0  # hist pos 0 (sim 1.0)
    table[2, 0] = 10.0  # hist pos 2 (sim 1.0 - tie!)
    table[3, 1] = 10.0  # hist pos 3 (sim 0.0)
    cand_idx = np.array([0, -1], dtype=np.int64)
    hist_idx = np.array([1, -1, 2, 3], dtype=np.int64)

    cos_base, mask_base, rec_none = _extract_feed_history_features(cand_idx, hist_idx, table, top_history=5, use_recency=False)
    cos_rec, mask_rec, rec = _extract_feed_history_features(cand_idx, hist_idx, table, top_history=5, use_recency=True)
    assert rec_none is None
    np.testing.assert_array_equal(cos_base, cos_rec)
    np.testing.assert_array_equal(mask_base, mask_rec)

    # Valid slots: 3 valid history events (pos 0, 2, 3); tied sim=1.0 orders pos 0 before pos 2.
    np.testing.assert_allclose(cos_rec[0, :3], [1.0, 1.0, 0.0], atol=1e-5)
    np.testing.assert_array_equal(mask_rec[0], [1.0, 1.0, 1.0, 0.0, 0.0])
    np.testing.assert_allclose(rec[0], [0.0, 2.0 / 256.0, 3.0 / 256.0, 0.0, 0.0])
    # Candidate with missing embedding (-1) gets all zeros and mask=0.
    np.testing.assert_array_equal(mask_rec[1], [0.0, 0.0, 0.0, 0.0, 0.0])
    np.testing.assert_array_equal(cos_rec[1], [0.0, 0.0, 0.0, 0.0, 0.0])


def test_build_error_pairs_deterministic_and_rank_gap_sign(tmp_path, monkeypatch):
    monkeypatch.setenv("AVITO_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("AVITO_WORK_DIR", str(tmp_path / "work"))
    load_embeddings.cache_clear()

    ts_win = msk_timestamp("2026-09-18")
    _write_synthetic_split(
        tmp_path / "data", "train",
        [{"feed_id": 1, "user_id": 10, "timestamp": ts_win, "size": 40}],
        seed=7,
    )
    raw = pl.read_parquet(tmp_path / "data" / "train" / "impressions" / "0000.parquet")
    items = raw["item_id"].to_list()[0]
    # Construct deterministic Solo scores: item[0] is target at rank 35 (missed!), items[1..39] scored descending.
    targets = [1] + [0] * 39
    scores = [5.0] + [40.0 - i for i in range(1, 40)]  # item[0] has score 5.0 -> rank 36 (>= 31).
    win_df = pl.DataFrame({
        "feed_id": [1] * 40,
        "user_id": [10] * 40,
        "item_id": items,
        "target": targets,
        "score": scores,
    })
    # Secondary model ranks item[0] at the very top (score 100.0) -> positive rank_gap!
    sec_df = pl.DataFrame({
        "feed_id": [1] * 40,
        "item_id": items,
        "score": [100.0] + [1.0] * 39,
    })
    base_params = residual_config(Config({"residual": {
        "solo_run": "s", "stage2_run": "st", "train_from": "2026-09-17", "train_until": "2026-09-20",
        "min_feed_size": 35, "max_feed_size": 50, "positive_min_rank": 31, "negatives_per_positive": 4,
        "use_recency": False,
    }}))
    rec_params = {**base_params, "use_recency": True}
    d_cos = _build_error_pairs(win_df, base_params, sec_df)
    d_rec = _build_error_pairs(win_df, rec_params, sec_df)

    assert d_cos["n_pairs"] == 4
    np.testing.assert_array_equal(d_cos["pos_idx"], d_rec["pos_idx"])
    np.testing.assert_array_equal(d_cos["neg_idx"], d_rec["neg_idx"])
    # Check cosine & mask columns match identically between cos and recency arms.
    np.testing.assert_array_equal(d_cos["X_items"][:, :17], d_rec["X_items"][:, :17])
    # Rank gap for missed positive item[0] (Solo rank 36, secondary rank 1) must be positive.
    pos_row = int(d_cos["pos_idx"][0])
    assert d_cos["X_items"][pos_row, -1] > 0.8
    # Sanity check _compute_rank_gap directly when secondary puts item lower than Solo.
    gap_df = pl.DataFrame({"feed_id": [1, 1], "solo": [10.0, 1.0], "sec": [1.0, 10.0]})
    gaps = _compute_rank_gap(gap_df, "solo", "sec").to_numpy()
    assert gaps[0] == pytest.approx(-1.0) and gaps[1] == pytest.approx(1.0)
    assert _feed_zscore(np.array([5.0, 5.0]), np.array([1, 1])).tolist() == [0.0, 0.0]
    load_embeddings.cache_clear()


def test_temporal_leakage_guards(tmp_path, monkeypatch):
    monkeypatch.setenv("AVITO_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("AVITO_WORK_DIR", str(tmp_path / "work"))
    solo_dir = tmp_path / "work" / "runs" / "E-leaky-solo"
    (solo_dir / "model").mkdir(parents=True)
    (solo_dir / "model" / "model.json").write_text(json.dumps({"type": "nn_ranker", "params": {"arch": "solo_transformer"}}))
    (solo_dir / "config.json").write_text(json.dumps({"data": {"train_until": "2026-09-19"}}))

    cfg = Config({
        "_path": str(tmp_path / "c.py"),
        "update_readme": False,
        "experiment": {"id": "E-test-leak", "seed": 1, "baseline": ""},
        "residual": {"solo_run": "E-leaky-solo", "stage2_run": "st", "train_from": "2026-09-17", "train_until": "2026-09-20"},
    })
    with pytest.raises(ValueError, match="train_until"):
        train(cfg)


def test_end_to_end_residual_train_predict_and_evaluate(tmp_path, monkeypatch):
    data_root = tmp_path / "data"
    work_root = tmp_path / "work"
    monkeypatch.setenv("AVITO_DATA_DIR", str(data_root))
    monkeypatch.setenv("AVITO_WORK_DIR", str(work_root))
    load_embeddings.cache_clear()

    ts_pre = msk_timestamp("2026-09-16")
    ts_win = msk_timestamp("2026-09-18")
    train_feeds = [
        *[
            {"feed_id": 100 + i, "user_id": i, "timestamp": ts_pre, "size": 10}
            for i in range(6)
        ],
        *[
            {"feed_id": 200 + i, "user_id": i, "timestamp": ts_win, "size": 105}
            for i in range(10)
        ],
    ]
    val_feeds = [
        {"feed_id": 300 + i, "user_id": 100 + i, "timestamp": ts_win, "size": size}
        for i, size in enumerate([10, 25, 60, 105, 105])
    ]
    test_feeds = [
        {"feed_id": 400 + i, "user_id": 200 + i, "timestamp": ts_win, "size": 10 if i < 2 else 105}
        for i in range(4)
    ]
    _write_synthetic_split(data_root, "train", train_feeds, seed=11)
    _write_synthetic_split(data_root, "val", val_feeds, seed=12)
    _write_synthetic_split(data_root, "test", test_feeds, seed=13, with_target=False)
    for split in ("train", "val", "test"):
        _write_v1_cache(data_root, work_root, split)

    # 1. Train frozen Solo pretrain before 2026-09-17.
    solo_cfg = Config({
        "_path": str(tmp_path / "solo.py"),
        "update_readme": False,
        "experiment": {"id": "E-solo-pre", "seed": 1, "baseline": ""},
        "data": {"feature_version": "v1", "train_until": "2026-09-17"},
        "nn": {
            "arch": "solo_transformer", "width": 16, "heads": 2, "enc_layers": 1, "cross_layers": 1,
            "set_layers": 1, "num_intents": 4, "pair_metrics": 2, "pair_proj_dim": 8, "pair_gates": 2,
            "use_tabular": False, "tabular_columns": None, "use_numeric_ple": False,
            "max_steps": 1, "eval_every": 1, "warmup": 1, "batch_feeds": 4, "eval_batch_feeds": 4,
            "workers": 0, "device": "cpu", "dropout": 0.0, "attention_budget": 1_000_000,
        },
        "hooks": [],
    })
    train(solo_cfg)

    # 2. Train frozen LightGBM teacher before 2026-09-17.
    teacher_cfg = Config({
        "_path": str(tmp_path / "teacher.py"),
        "update_readme": False,
        "experiment": {"id": "E-lgb-teacher", "seed": 1, "baseline": ""},
        "data": {
            "feature_version": "v1", "feature_blocks": ["user_item"],
            "train_until": "2026-09-17", "neg_per_feed": 0, "context": False,
            "drop_features": ["h_argmax_src", "h_max_s0"],
        },
        "model": {
            "type": "lgbm_ranker", "num_boost_round": 2, "eval_every": 2,
            "params": {"objective": "lambdarank", "num_leaves": 7, "min_data_in_leaf": 2, "num_threads": 2, "seed": 1},
        },
        "hooks": [],
    })
    train(teacher_cfg)

    # 3. Write Stage2 base predictions (val, val_aged, test) covering all candidates.
    stage2_dir = work_root / "runs" / "E-stage2-base"
    stage2_dir.mkdir(parents=True)
    rng = np.random.default_rng(99)
    val_keys = pl.read_parquet(data_root / "val" / "impressions" / "0000.parquet").select("feed_id", "item_id").explode("item_id")
    test_keys = pl.read_parquet(data_root / "test" / "impressions" / "0000.parquet").select("feed_id", "item_id").explode("item_id")
    stage2_val = val_keys.with_columns(pl.Series("score", rng.normal(size=val_keys.height).astype(np.float32)))
    stage2_aged = val_keys.with_columns(pl.Series("score", rng.normal(size=val_keys.height).astype(np.float32)))
    stage2_test = test_keys.with_columns(pl.Series("score", rng.normal(size=test_keys.height).astype(np.float32)))
    stage2_val.write_parquet(stage2_dir / "val_pred.parquet")
    stage2_aged.write_parquet(stage2_dir / "val_aged.parquet")
    stage2_test.write_parquet(stage2_dir / "test_pred.parquet")
    test_keys.select(
        pl.col("feed_id").cast(pl.Int32), pl.col("item_id").cast(pl.Int32), pl.lit(0.0, dtype=pl.Float32).alias("score")
    ).write_parquet(data_root / "sample_submission.parquet")

    # 4. Train residual cos arm and verify non-long feeds keep exact Stage2 scores + val_aged written.
    cos_cfg = Config({
        "_path": str(tmp_path / "cos.py"),
        "update_readme": False,
        "experiment": {"id": "E-res-cos", "seed": 42, "baseline": "E-stage2-base"},
        "data": {"feature_version": "v1"},
        "residual": {
            "solo_run": "E-solo-pre", "stage2_run": "E-stage2-base",
            "train_from": "2026-09-17", "train_until": "2026-09-20",
            "min_feed_size": 101, "max_feed_size": 300,
            "epochs": 2, "batch_size": 32, "hidden_dim": 8, "device": "cpu",
        },
        "hooks": [],
    })
    res_cos = train(cos_cfg)
    assert res_cos["train"]["feeds"] >= 5 and res_cos["train"]["rows"] >= 5
    cos_val = pl.read_parquet(work_root / "runs" / "E-res-cos" / "val_pred.parquet")
    cos_aged = pl.read_parquet(work_root / "runs" / "E-res-cos" / "val_aged.parquet")
    joined_short = val_keys.join(stage2_val.rename({"score": "base"}), on=["feed_id", "item_id"]) \
        .join(cos_val.rename({"score": "cand"}), on=["feed_id", "item_id"]) \
        .filter(pl.col("feed_id") < 303)
    np.testing.assert_array_equal(joined_short["base"].to_numpy(), joined_short["cand"].to_numpy())
    assert cos_aged.height == val_keys.height

    # 5. Train recency-rank-gap arm (reusing Solo window cache + scoring secondary teacher).
    gap_cfg_path = tmp_path / "gap_config.py"
    gap_cfg_path.write_text(
        "experiment = dict(id='E-res-rec-gap', seed=42, baseline='E-res-cos')\n"
        "data = dict(feature_version='v1')\n"
        "residual = dict(\n"
        "    solo_run='E-solo-pre', stage2_run='E-stage2-base', secondary_run='E-lgb-teacher',\n"
        "    train_from='2026-09-17', train_until='2026-09-20', min_feed_size=101, max_feed_size=300,\n"
        "    use_recency=True, epochs=2, batch_size=32, hidden_dim=8, device='cpu',\n"
        ")\n"
        "hooks = []\n"
    )
    from avito_rank.core.config import load_config
    gap_cfg = load_config(gap_cfg_path)
    gap_cfg.update_readme = False
    res_gap = train(gap_cfg)
    assert res_gap["n_features"] == 26

    # 6. Run tools/predict.py for test submission and val_aged reload, then tools/evaluate_residual.py.
    repo = Path(__file__).resolve().parents[1]
    env = {**os.environ, "PYTHONPATH": str(repo / "src"), "AVITO_DATA_DIR": str(data_root), "AVITO_WORK_DIR": str(work_root)}
    pred_test = subprocess.run([sys.executable, str(repo / "tools" / "predict.py"), str(gap_cfg_path)],
                               capture_output=True, text=True, env=env)
    assert pred_test.returncode == 0, pred_test.stderr
    assert (work_root / "runs" / "E-res-rec-gap" / "test_pred.parquet").is_file()
    assert (work_root / "submissions" / "E-res-rec-gap.parquet").is_file()

    aged_out = work_root / "runs" / "E-res-rec-gap" / "val_aged_recheck.parquet"
    pred_aged = subprocess.run(
        [sys.executable, str(repo / "tools" / "predict.py"), str(gap_cfg_path),
         "--split", "val", "--pred-name", "val_aged.parquet", "--output", str(aged_out)],
        capture_output=True, text=True, env=env,
    )
    assert pred_aged.returncode == 0, pred_aged.stderr
    assert aged_out.is_file()

    # Verify tools/evaluate_residual.py works end-to-end on the produced runs.
    val_cfg = tmp_path / "validation.py"
    val_cfg.write_text(
        "validation = dict(baseline_run='E-stage2-base', candidate_runs=['E-res-cos', 'E-res-rec-gap'], "
        "public_feed_counts=[1, 1, 1, 1], aged_pred_name='val_aged.parquet', min_delta=0.002, bootstrap_samples=10, seed=42)\n"
    )
    eval_res = subprocess.run(
        [sys.executable, str(repo / "tools" / "evaluate_residual.py"), str(val_cfg), "--candidate", "E-res-cos"],
        capture_output=True, text=True, env=env,
    )
    assert eval_res.returncode == 0, eval_res.stderr
    metrics = json.loads(eval_res.stdout)["metrics"]
    assert "gate_passed" in metrics and "long_recall_delta" in metrics
    load_embeddings.cache_clear()
