"""Quick H-063 gate: score-add gd1_ch_max on top of a saved val prediction.

Builds only the val part of the gd1 cache from the already-computed diffusion
artifacts, then reports coverage, val NDCG and paired bootstrap for a fixed
z-score weight. No training and no val labels in feature construction.
"""
import argparse

import numpy as np
import polars as pl

from avito_rank.core.paths import feature_dir, work_dir
from avito_rank.features.gd1 import build_cache
from avito_rank.features.tabular import load_table
from avito_rank.loaders.reader import impression_files
from avito_rank.metrics import ndcg_report, paired_bootstrap


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", default="E-20261124-lgb-covis-full")
    parser.add_argument("--alpha", type=float, default=0.10)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    build_cache("gd1_diag", "2026-09-15", "2026-09-17", 0,
                ("val",), args.workers, artifact_version="gd1")
    gd1 = pl.concat([
        pl.read_parquet(path)
        for path in sorted((feature_dir("gd1_diag", "val")).glob("*.parquet"))
    ])
    base = pl.read_parquet(work_dir() / "runs" / args.base / "val_pred.parquet")
    data_cfg = {"feature_version": "v1", "extra_feature_versions": ["cf1"],
                "train_from": "2026-09-17"}
    val = load_table("val", data_cfg).frame.select("feed_id", "item_id", "target")
    frame = val.join(base.select("feed_id", "item_id", "score"), on=["feed_id", "item_id"], how="inner")
    frame = frame.join(gd1.select("feed_id", "item_id", "gd1_ch_max"),
                       on=["feed_id", "item_id"], how="left")
    x = frame["gd1_ch_max"].to_numpy().astype(np.float64)
    finite = np.isfinite(x)
    coverage = float(finite.mean())
    # Rank within the feed: a global z-score mixes feeds with different score scales.
    frame = frame.with_columns(pl.col("gd1_ch_max").cast(pl.Float64).fill_nan(None).alias("_x"))
    frame = frame.with_columns(
        ((pl.col("_x") - pl.col("_x").mean().over("feed_id"))
         / pl.col("_x").std().over("feed_id").clip(lower_bound=1e-8)).fill_null(0.0).alias("_z")
    )
    z = frame["_z"].to_numpy().astype(np.float64)
    feed = frame["feed_id"].to_numpy()
    target = frame["target"].to_numpy()
    score_a = frame["score"].to_numpy().astype(np.float64)  # base model is already calibrated
    score_b = score_a + args.alpha * z
    report_a, report_b = ndcg_report(feed, score_a, target), ndcg_report(feed, score_b, target)
    boot = paired_bootstrap(feed, score_a, score_b, target)
    print({
        "base": args.base, "alpha": args.alpha, "coverage": round(coverage, 4),
        "base_ndcg": round(report_a["ndcg"], 6), "with_gd1_ndcg": round(report_b["ndcg"], 6),
        "base_ndcg30": round(report_a["ndcg_at_30"], 6),
        "with_gd1_ndcg30": round(report_b["ndcg_at_30"], 6), "bootstrap": boot,
    })
    ok = coverage >= 0.5 and boot["delta"] >= 0.001 and boot["ci95"][0] > 0
    print("GATE", "PASS" if ok else "FAIL")


if __name__ == "__main__":
    main()
