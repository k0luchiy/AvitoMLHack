"""03 — univariate distributions and missingness."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from analysis.src import plots
from analysis.src.common import (
    candidate_sample,
    load_config,
    load_features,
    save_csv,
)

from avito_rank.features.context import add_context

EXCLUDE = {"feed_id", "timestamp", "user_id", "item_id", "target", "pos", "item_id__embedding_idx"}


def summary(df: pl.DataFrame, split: str) -> pl.DataFrame:
    features = [c for c in df.columns if c not in EXCLUDE]
    rows = []
    for c in features:
        s = df[c]
        if s.dtype not in (pl.Float32, pl.Float64, pl.Int8, pl.Int16, pl.Int32):
            continue
        valid = s.drop_nans() if s.dtype in (pl.Float32, pl.Float64) else s
        q = valid.quantile([0.01, 0.5, 0.99])
        rows.append(
            {
                "split": split,
                "feature": c,
                "mean": valid.mean(),
                "std": valid.std(),
                "min": valid.min(),
                "p01": q[0],
                "p50": q[1],
                "p99": q[2],
                "max": valid.max(),
                "null_share": s.null_count() / max(df.height, 1),
                "nan_share": s.is_nan().mean() if s.dtype in (pl.Float32, pl.Float64) else 0.0,
            }
        )
    return pl.DataFrame(rows)


def main() -> None:
    plots.setup_style()
    cfg = load_config()

    # 1. Raw candidate-level f1-f5 and category frequencies.
    raw_rows = []
    for split in ("train", "val", "test"):
        n_files = cfg["train_shards"] if split == "train" else None
        n = cfg["sample_candidates"] if split == "train" else None
        df = candidate_sample(
            cfg, split, n_files=n_files, n=n,
            columns=["category_id", "f1", "f2", "f3", "f4", "f5"],
            seed=cfg["seed"],
        )
        raw_rows.append((split, df))

    fig, axes = plots.plt.subplots(2, 3, figsize=(13, 7))
    axes = axes.ravel()
    for i, col in enumerate(["f1", "f2", "f3", "f4", "f5"]):
        ax = axes[i]
        for split, df in raw_rows:
            vals = np.sort(df[col].to_numpy())
            vals = vals[np.isfinite(vals)]
            if len(vals):
                ax.plot(vals, np.arange(1, len(vals) + 1) / len(vals),
                        label=split, color=plots.SPLIT_COLORS.get(split), linewidth=1.4)
        ax.set_title(f"{col} — ECDF")
        ax.set_xlabel(col)
        ax.set_ylabel("CDF")
        if i == 0:
            ax.legend()
    axes[5].axis("off")
    plots.save(fig, cfg, "11_f1_f5_histograms.png")

    # 2. Category frequency.
    cat_rows = []
    for split, df in raw_rows:
        vc = df["category_id"].value_counts().sort("count", descending=True).head(25)
        vc = vc.with_columns(
            (pl.col("count") / df.height).alias("share"),
            pl.lit(split).alias("split"),
        )
        cat_rows.append(vc)
    cats = pl.concat(cat_rows)
    save_csv(cats, cfg, "category_freq.csv")
    train_cat = cats.filter(pl.col("split") == "train")
    plots.bar(
        [str(c) for c in train_cat["category_id"].to_list()],
        (train_cat["share"] * 100).to_list(),
        cfg,
        "12_category_frequency.png",
        "Category frequency (train sample, top-25)",
        "category_id",
        "share, %",
    )

    # 3. Feed size and history distributions.
    feed_sizes = {}
    histories = {}
    for split in ("train", "val", "test"):
        n_files = cfg["train_shards"] if split == "train" else None
        files = sorted((cfg["data_dir"] / split / "impressions").glob("part-*.parquet"))
        if n_files:
            files = files[:n_files]
        lf = pl.scan_parquet([str(p) for p in files])
        d = lf.select(
            pl.col("item_id").list.len().alias("n_cand"),
            pl.col("history__item_id").list.len().alias("h_len"),
        ).collect(engine="streaming")
        feed_sizes[split] = d["n_cand"].to_numpy()
        histories[split] = d["h_len"].to_numpy()

    plots.hist_overlay(
        {k: v for k, v in feed_sizes.items()},
        cfg,
        "13_candidates_per_feed.png",
        "Candidates per feed",
        "candidates",
        bins=80,
    )
    plots.hist_overlay(
        histories,
        cfg,
        "14_history_length.png",
        "History length",
        "events",
        bins=80,
    )

    # 4. Feature cache summary: full val, train sample.
    val = load_features(cfg, "val")
    train = load_features(cfg, "train", n_files=10)
    fsummary = pl.concat([summary(train, "train"), summary(val, "val")])
    save_csv(fsummary, cfg, "feature_summary.csv")

    # 5. Context features on val (computed on the full feed, as the model sees them).
    val_ctx = add_context(val)
    ctx_cols = [c for c in val_ctx.columns if c.endswith("_rk") or c.endswith("_dm") or c in ("feed_size", "cat_share_feed")]
    ctx_summary = summary(val_ctx.select(["feed_id", "target"] + ctx_cols), "val")
    save_csv(ctx_summary, cfg, "context_summary.csv")

    # 6. Missingness of cached features.
    miss = (
        fsummary.filter(pl.col("split") == "val")
        .select("feature", "nan_share")
        .sort("nan_share", descending=True)
        .head(25)
    )
    plots.bar(
        miss["feature"].to_list(),
        (miss["nan_share"] * 100).to_list(),
        cfg,
        "15_feature_missingness.png",
        "Top-25 features by NaN share (val)",
        "feature",
        "NaN share, %",
        horizontal=True,
        figsize=(9, 7),
        color=plots.PALETTE[2],
    )

    # 7. Histogram grid for key model features.
    key_features = [c for c in ["f1", "f3", "dot", "cos", "h_max", "h_max8",
                                "h_max_s1", "h_top5", "cat_cnt", "cat_frac",
                                "cc_max", "feed_size"] if c in val_ctx.columns]
    fig, axes = plots.plt.subplots(3, 4, figsize=(15, 9))
    axes = axes.ravel()
    for i, col in enumerate(key_features):
        ax = axes[i]
        v = val_ctx[col].to_numpy()
        v = v[np.isfinite(v)]
        ax.hist(v, bins=60, color=plots.PALETTE[0], alpha=0.85)
        ax.set_title(col)
        ax.set_xlabel(col)
        ax.set_ylabel("count")
    for j in range(len(key_features), len(axes)):
        axes[j].axis("off")
    plots.save(fig, cfg, "16_key_feature_histograms.png")

    print("\nFeature summary (val, top by NaN):")
    print(fsummary.filter(pl.col("split") == "val").sort("nan_share", descending=True).head(15))


if __name__ == "__main__":
    main()
