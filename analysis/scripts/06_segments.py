"""06 — segment analysis: target rate and model NDCG by feed segments."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from analysis.src import plots
from analysis.src.common import (
    bootstrap_ci,
    feed_stats,
    load_config,
    per_feed_ndcg,
    save_csv,
)

FEED_SIZE_BINS = ["5-20", "21-50", "51-100", "101-200", "201-300"]
HISTORY_BINS = ["0", "1-15", "16-63", "64-127", "128-255", "256"]
POS_BINS = ["1", "2", "3-5", "6+"]


def add_bins(df: pl.DataFrame) -> pl.DataFrame:
    return df.with_columns(
        pl.when(pl.col("n_cand") <= 20).then(pl.lit("5-20"))
        .when(pl.col("n_cand") <= 50).then(pl.lit("21-50"))
        .when(pl.col("n_cand") <= 100).then(pl.lit("51-100"))
        .when(pl.col("n_cand") <= 200).then(pl.lit("101-200"))
        .otherwise(pl.lit("201-300"))
        .alias("feed_size_bin"),
        pl.when(pl.col("h_len") == 0).then(pl.lit("0"))
        .when(pl.col("h_len") <= 15).then(pl.lit("1-15"))
        .when(pl.col("h_len") <= 63).then(pl.lit("16-63"))
        .when(pl.col("h_len") <= 127).then(pl.lit("64-127"))
        .when(pl.col("h_len") <= 255).then(pl.lit("128-255"))
        .otherwise(pl.lit("256"))
        .alias("history_bin"),
        pl.when(pl.col("n_pos") == 1).then(pl.lit("1"))
        .when(pl.col("n_pos") == 2).then(pl.lit("2"))
        .when(pl.col("n_pos") <= 5).then(pl.lit("3-5"))
        .otherwise(pl.lit("6+"))
        .alias("positives_bin"),
    )


def segment_table(df: pl.DataFrame, col: str, order: list[str], segment_name: str) -> pl.DataFrame:
    rows = []
    for key, part in df.group_by(col, maintain_order=True):
        key = key[0] if isinstance(key, tuple) else key
        values = part["ndcg"].to_numpy()
        lo, hi = bootstrap_ci(values, n_boot=1000, seed=42)
        n = int(part["n_cand_raw"].sum())
        k = int(part["n_pos"].sum())
        rows.append(
            {
                "segment": segment_name,
                "bucket": str(key),
                "feeds": part.height,
                "candidates": n,
                "positives": k,
                "target_rate": k / n if n else float("nan"),
                "ndcg": float(values.mean()),
                "ndcg_ci95_low": lo,
                "ndcg_ci95_high": hi,
            }
        )
    out = pl.DataFrame(rows)
    out = out.sort(
        pl.col("bucket").replace_strict({v: i for i, v in enumerate(order)}, default=99)
    )
    return out


def main() -> None:
    plots.setup_style()
    cfg = load_config()

    feeds = add_bins(feed_stats(cfg, "val"))
    pred_path = cfg["runs_dir"] / cfg["model_run"] / "val_pred.parquet"
    if not pred_path.exists():
        raise FileNotFoundError(
            f"{pred_path}: run tools/train.py and tools/predict.py for {cfg['model_run']} first"
        )
    scores = pl.read_parquet(pred_path)
    # Read the full target table from the cache (keys + target only).
    targets = (
        pl.scan_parquet([str(p) for p in sorted((cfg["features_dir"] / "val").glob("*.parquet"))])
        .select("feed_id", "item_id", "target")
        .collect(engine="streaming")
    )
    scored = scores.join(targets, on=["feed_id", "item_id"], how="left", validate="1:1")
    per_feed = per_feed_ndcg(scored)
    # Feed size from the raw feed table; the prediction table also has n_cand.
    per_feed = per_feed.join(
        feeds.select("feed_id", "h_len", "n_cand", "n_pos"),
        on="feed_id",
        how="left",
        suffix="_raw",
    )
    per_feed = add_bins(per_feed)
    save_csv(per_feed, cfg, "ndcg_by_feed.csv")

    size = segment_table(per_feed, "feed_size_bin", FEED_SIZE_BINS, "feed_size")
    hist = segment_table(per_feed, "history_bin", HISTORY_BINS, "history")
    pos = segment_table(per_feed, "positives_bin", POS_BINS, "positives")
    seg = pl.concat([size, hist, pos])
    save_csv(seg, cfg, "segment_stats.csv")

    plots.bar(
        size["bucket"].to_list(),
        size["ndcg"].to_list(),
        cfg,
        "24_ndcg_by_feed_size.png",
        "Model NDCG by feed size (val)",
        "candidates per feed",
        "NDCG",
        errors=[
            (size["ndcg"] - size["ndcg_ci95_low"]).to_list(),
            (size["ndcg_ci95_high"] - size["ndcg"]).to_list(),
        ],
        figsize=(8, 4),
    )
    plots.bar(
        hist["bucket"].to_list(),
        hist["ndcg"].to_list(),
        cfg,
        "25_ndcg_by_history.png",
        "Model NDCG by history length (val)",
        "history events",
        "NDCG",
        errors=[
            (hist["ndcg"] - hist["ndcg_ci95_low"]).to_list(),
            (hist["ndcg_ci95_high"] - hist["ndcg"]).to_list(),
        ],
        figsize=(8, 4),
    )
    plots.bar(
        pos["bucket"].to_list(),
        pos["ndcg"].to_list(),
        cfg,
        "26_ndcg_by_positives.png",
        "Model NDCG by number of positives in the feed",
        "positives",
        "NDCG",
        errors=[
            (pos["ndcg"] - pos["ndcg_ci95_low"]).to_list(),
            (pos["ndcg_ci95_high"] - pos["ndcg"]).to_list(),
        ],
        figsize=(8, 4),
    )

    # NDCG distribution.
    plots.hist(
        per_feed["ndcg"].to_numpy(),
        cfg,
        "27_ndcg_distribution.png",
        "Per-feed NDCG distribution (val)",
        "NDCG",
        bins=60,
    )

    # NDCG vs feed size scatter (sampled for readability).
    sample = per_feed.sample(n=min(5000, per_feed.height), seed=cfg["seed"], shuffle=True)
    plots.scatter(
        sample["n_cand_raw"].to_numpy(),
        sample["ndcg"].to_numpy(),
        cfg,
        "28_ndcg_vs_feed_size.png",
        "NDCG vs feed size (sample of 5k feeds)",
        "candidates per feed",
        "NDCG",
        alpha=0.25,
        size=8,
    )

    print("\nSegment stats:")
    print(seg)


if __name__ == "__main__":
    main()
