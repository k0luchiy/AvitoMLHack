"""02 — target analysis: rates, positives per feed, slices."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from analysis.src import plots
from analysis.src.common import (
    candidate_sample,
    feed_stats,
    load_config,
    save_csv,
    wilson_ci,
)


FEED_SIZE_BINS = ["5-20", "21-50", "51-100", "101-200", "201-300"]
HISTORY_BINS = ["0", "1-15", "16-63", "64-127", "128-255", "256"]


def add_feed_bins(df: pl.DataFrame) -> pl.DataFrame:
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
        pl.from_epoch(pl.col("timestamp") + 3 * 3600, time_unit="s").dt.date().alias("date_msk"),
    )


def rate_table(df: pl.DataFrame, group_col: str, order: list[str] | None = None) -> pl.DataFrame:
    rows = []
    for key, part in df.group_by(group_col, maintain_order=True):
        key = key[0] if isinstance(key, tuple) else key
        n = int(part["n_cand"].sum())
        k = int(part["n_pos"].sum())
        lo, hi = wilson_ci(k, n)
        rows.append(
            {
                group_col: key,
                "feeds": part.height,
                "candidates": n,
                "positives": k,
                "target_rate": k / n if n else float("nan"),
                "ci95_low": lo,
                "ci95_high": hi,
                "positives_per_feed": float(part["n_pos"].mean()),
            }
        )
    out = pl.DataFrame(rows)
    if order:
        out = out.with_columns(pl.col(group_col).cast(pl.String)).sort(
            pl.col(group_col).replace_strict({v: i for i, v in enumerate(order)}, default=99)
        )
    else:
        out = out.sort(group_col)
    return out


def main() -> None:
    plots.setup_style()
    cfg = load_config()

    stats = {}
    for split in ("train", "val"):
        n = cfg["train_shards"] if split == "train" else None
        stats[split] = add_feed_bins(feed_stats(cfg, split, n=n))

    overall_rows = []
    for split, df in stats.items():
        n = int(df["n_cand"].sum())
        k = int(df["n_pos"].sum())
        lo, hi = wilson_ci(k, n)
        overall_rows.append(
            {
                "split": split,
                "feeds": df.height,
                "candidates": n,
                "positives": k,
                "target_rate": k / n,
                "ci95_low": lo,
                "ci95_high": hi,
                "positives_per_feed_mean": float(df["n_pos"].mean()),
                "positives_per_feed_median": float(df["n_pos"].median()),
                "positives_per_feed_max": int(df["n_pos"].max()),
                "feeds_without_positives": int((df["n_pos"] == 0).sum()),
            }
        )
    overall = pl.DataFrame(overall_rows)
    save_csv(overall, cfg, "target_overall.csv")

    by_size = pl.concat(
        [
            rate_table(df, "feed_size_bin", FEED_SIZE_BINS).with_columns(pl.lit(split).alias("split"))
            for split, df in stats.items()
        ]
    )
    save_csv(by_size, cfg, "target_by_feed_size.csv")
    train_size = by_size.filter(pl.col("split") == "train")
    plots.bar(
        train_size["feed_size_bin"].to_list(),
        (train_size["target_rate"] * 100).to_list(),
        cfg,
        "05_target_by_feed_size.png",
        "Target rate by feed size (train sample)",
        "candidates per feed",
        "target rate, %",
        errors=[
            (train_size["target_rate"] - train_size["ci95_low"]) * 100,
            (train_size["ci95_high"] - train_size["target_rate"]) * 100,
        ],
    )

    by_hist = pl.concat(
        [
            rate_table(df, "history_bin", HISTORY_BINS).with_columns(pl.lit(split).alias("split"))
            for split, df in stats.items()
        ]
    )
    save_csv(by_hist, cfg, "target_by_history.csv")
    train_hist = by_hist.filter(pl.col("split") == "train")
    plots.bar(
        train_hist["history_bin"].to_list(),
        (train_hist["target_rate"] * 100).to_list(),
        cfg,
        "06_target_by_history.png",
        "Target rate by history length (train sample)",
        "history events",
        "target rate, %",
        errors=[
            (train_hist["target_rate"] - train_hist["ci95_low"]) * 100,
            (train_hist["ci95_high"] - train_hist["target_rate"]) * 100,
        ],
    )

    # Per-split feed-size / history figures for train vs val.
    split_size = []
    for split, df in stats.items():
        part = rate_table(df, "feed_size_bin", FEED_SIZE_BINS).with_columns(pl.lit(split).alias("split"))
        split_size.append(part)
    split_size = pl.concat(split_size)
    save_csv(split_size, cfg, "target_by_feed_size_split.csv")

    def ci_errors(df, key, order, split):
        rows = {r[key]: r for r in df.filter(pl.col("split") == split).iter_rows(named=True)}
        return [
            [(rows[b]["target_rate"] - rows[b]["ci95_low"]) * 100 for b in order],
            [(rows[b]["ci95_high"] - rows[b]["target_rate"]) * 100 for b in order],
        ]

    plots.grouped_bar(
        FEED_SIZE_BINS,
        {
            split: [
                float(split_size.filter((pl.col("split") == split) & (pl.col("feed_size_bin") == b))["target_rate"][0] * 100)
                for b in FEED_SIZE_BINS
            ]
            for split in ("train", "val")
        },
        cfg,
        "07_target_by_feed_size_split.png",
        "Target rate by feed size: train vs val",
        "candidates per feed",
        "target rate, %",
        errors={
            split: ci_errors(split_size, "feed_size_bin", FEED_SIZE_BINS, split)
            for split in ("train", "val")
        },
    )

    split_hist = []
    for split, df in stats.items():
        part = rate_table(df, "history_bin", HISTORY_BINS).with_columns(pl.lit(split).alias("split"))
        split_hist.append(part)
    split_hist = pl.concat(split_hist)
    save_csv(split_hist, cfg, "target_by_history_split.csv")
    plots.grouped_bar(
        HISTORY_BINS,
        {
            split: [
                float(split_hist.filter((pl.col("split") == split) & (pl.col("history_bin") == b))["target_rate"][0] * 100)
                for b in HISTORY_BINS
            ]
            for split in ("train", "val")
        },
        cfg,
        "08_target_by_history_split.png",
        "Target rate by history length: train vs val",
        "history events",
        "target rate, %",
        errors={
            split: ci_errors(split_hist, "history_bin", HISTORY_BINS, split)
            for split in ("train", "val")
        },
    )

    # Positives per feed distribution.
    pos_rows = []
    for split, df in stats.items():
        vc = df["n_pos"].value_counts().sort("n_pos")
        vc = vc.with_columns(pl.lit(split).alias("split"))
        pos_rows.append(vc)
    pos_dist = pl.concat(pos_rows)
    save_csv(pos_dist, cfg, "positives_per_feed.csv")
    fig, ax = plots.plt.subplots(figsize=(8, 4))
    for split, part in pos_dist.group_by("split"):
        split = split[0]
        part = part.sort("n_pos")
        share = part["count"] / part["count"].sum()
        ax.plot(part["n_pos"], share, marker=".", label=split,
                color=plots.SPLIT_COLORS.get(split))
    ax.set_yscale("log")
    ax.set_xlim(0, 30)
    ax.set_title("Share of feeds by number of positives")
    ax.set_xlabel("positives in a feed")
    ax.set_ylabel("share of feeds (log)")
    ax.legend()
    plots.save(fig, cfg, "09_positives_per_feed.png")

    # Category target rates (candidate level).
    cat_rows = []
    for split in ("train", "val"):
        n_files = cfg["train_shards"] if split == "train" else None
        cand = candidate_sample(
            cfg, split, n_files=n_files, n=2_000_000 if split == "train" else None,
            columns=["category_id", "target"], seed=cfg["seed"],
        )
        rows = []
        for cat, part in cand.group_by("category_id", maintain_order=True):
            cat = cat[0] if isinstance(cat, tuple) else cat
            n = part.height
            k = int(part["target"].sum())
            lo, hi = wilson_ci(k, n)
            rows.append(
                {
                    "split": split,
                    "category_id": int(cat),
                    "candidates": n,
                    "positives": k,
                    "target_rate": k / n,
                    "ci95_low": lo,
                    "ci95_high": hi,
                }
            )
        cat_rows.extend(rows)
    cats = pl.DataFrame(cat_rows).sort(["split", "candidates"], descending=[False, True])
    save_csv(cats, cfg, "target_by_category.csv")

    top = (
        cats.filter(pl.col("split") == "train")
        .sort("candidates", descending=True)
        .head(15)
    )
    plots.bar(
        [f"{c}" for c in top["category_id"].to_list()],
        (top["target_rate"] * 100).to_list(),
        cfg,
        "10_target_by_category.png",
        "Target rate by category (top-15 by volume, train)",
        "category_id",
        "target rate, %",
        errors=[
            (top["target_rate"] - top["ci95_low"]) * 100,
            (top["ci95_high"] - top["target_rate"]) * 100,
        ],
    )

    # Day-level target rate.
    day_rows = []
    for split, df in stats.items():
        rows = []
        for day, part in df.group_by("date_msk", maintain_order=True):
            day = day[0] if isinstance(day, tuple) else day
            n = int(part["n_cand"].sum())
            k = int(part["n_pos"].sum())
            lo, hi = wilson_ci(k, n)
            rows.append(
                {
                    "split": split,
                    "date": str(day),
                    "feeds": part.height,
                    "candidates": n,
                    "positives": k,
                    "target_rate": k / n,
                    "ci95_low": lo,
                    "ci95_high": hi,
                }
            )
        day_rows.extend(rows)
    days = pl.DataFrame(day_rows).sort(["split", "date"])
    save_csv(days, cfg, "target_by_day.csv")
    train_days = days.filter((pl.col("split") == "train") & (pl.col("feeds") >= 100))
    plots.line(
        train_days["date"].to_list(),
        (train_days["target_rate"] * 100).to_list(),
        cfg,
        "04_target_by_day.png",
        "Target rate by day (train sample, MSK; days with >=100 feeds)",
        "date",
        "target rate, %",
        rotate=45,
    )

    print("\nOverall target:")
    print(overall)
    print("\nTarget by feed size:")
    print(by_size)


if __name__ == "__main__":
    main()
