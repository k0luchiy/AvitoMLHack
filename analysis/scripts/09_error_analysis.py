"""09 — error analysis: worst feeds, missed positives, top-k recall."""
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
    ndcg_at_k,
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


def main() -> None:
    plots.setup_style()
    cfg = load_config()
    run_dir = cfg["runs_dir"] / cfg["model_run"]

    scores = pl.read_parquet(run_dir / "val_pred.parquet")
    targets = (
        pl.scan_parquet([str(p) for p in sorted((cfg["features_dir"] / "val").glob("*.parquet"))])
        .select("feed_id", "item_id", "target")
        .collect(engine="streaming")
    )
    df = scores.join(targets, on=["feed_id", "item_id"], how="left", validate="1:1")
    if df["target"].null_count():
        raise ValueError("targets missing for some val predictions")

    ks = [1, 5, 10, 20, 30]
    per_feed = []
    topk = {k: [] for k in ks}
    for feed_key, part in df.group_by("feed_id", maintain_order=True):
        feed_id = feed_key[0] if isinstance(feed_key, tuple) else feed_key
        y = part["target"].to_numpy().astype(float)
        s = part["score"].to_numpy()
        if y.sum() == 0:
            continue
        order = np.lexsort((y, -s))
        ys = y[order]
        n_pos = int(y.sum())
        first = int(np.argmax(ys)) + 1
        row = {
            "feed_id": feed_id,
            "n_cand": int(len(y)),
            "n_pos": n_pos,
            "ndcg": ndcg_at_k(y, s),
            "ndcg_at_10": ndcg_at_k(y, s, k=10),
            "ndcg_at_30": ndcg_at_k(y, s, k=30),
            "first_positive_rank": first,
            "positives_outside_top30": int(n_pos - ys[:30].sum()),
        }
        for k in ks:
            rec = float(ys[:k].sum() / n_pos)
            row[f"recall_at_{k}"] = rec
            topk[k].append(rec)
        per_feed.append(row)

    pf = pl.DataFrame(per_feed)
    feeds = feed_stats(cfg, "val").select("feed_id", "h_len", "n_cand")
    pf = pf.join(feeds, on="feed_id", how="left", suffix="_raw")
    pf = add_bins(pf)
    save_csv(pf, cfg, "error_feed_table.csv")

    # Top-k recall with feed bootstrap CI.
    recall_rows = []
    for k in ks:
        vals = np.asarray(topk[k])
        lo, hi = bootstrap_ci(vals, n_boot=1000, seed=cfg["seed"])
        recall_rows.append({"k": k, "recall": float(vals.mean()),
                            "ci95_low": lo, "ci95_high": hi})
    recall = pl.DataFrame(recall_rows)
    save_csv(recall, cfg, "topk_recall.csv")
    plots.line(
        recall["k"], recall["recall"], cfg, "39_topk_recall.png",
        "Share of positives in top-k (mean over feeds)",
        "k", "recall",
    )

    worst = pf.sort(["ndcg", "first_positive_rank"], descending=[False, True]).head(200)
    save_csv(worst, cfg, "worst_feeds.csv")

    # Error slices: zero-NDCG share and mean rank by segment.
    slices = []
    for col, order in (("feed_size_bin", FEED_SIZE_BINS), ("history_bin", HISTORY_BINS), ("positives_bin", POS_BINS)):
        for key, part in pf.group_by(col, maintain_order=True):
            key = key[0] if isinstance(key, tuple) else key
            slices.append(
                {
                    "segment": col,
                    "bucket": str(key),
                    "feeds": part.height,
                    "ndcg_mean": float(part["ndcg"].mean()),
                    "zero_ndcg_share": float((part["ndcg"] == 0).mean()),
                    "first_rank_mean": float(part["first_positive_rank"].mean()),
                    "outside_top30_mean": float(part["positives_outside_top30"].mean()),
                }
            )
    slices = pl.DataFrame(slices).sort(["segment", "bucket"])
    save_csv(slices, cfg, "error_slices.csv")

    top_worst = worst.head(20)
    fig, ax = plots.plt.subplots(figsize=(9, 6))
    positions = np.arange(len(top_worst))
    ax.barh(positions, top_worst["ndcg"].to_list(), color=plots.PALETTE[2])
    ax.set_yticks(positions)
    ax.set_yticklabels(top_worst["feed_id"].cast(pl.String).to_list())
    ax.invert_yaxis()
    ax.set_xlim(0.120, 0.127)
    ax.set_title("Worst 20 feeds: NDCG (zoomed)")
    ax.set_xlabel("NDCG")
    plots.save(fig, cfg, "40_worst_feeds.png")

    # Hard negatives: highest-scored negatives in the worst feeds.
    hard_rows = []
    for fid in worst.head(30)["feed_id"].to_list():
        part = df.filter(pl.col("feed_id") == fid).sort("score", descending=True)
        neg = part.filter(pl.col("target") == 0).head(5)
        for row in neg.iter_rows(named=True):
            hard_rows.append({"feed_id": fid, "item_id": row["item_id"], "score": row["score"]})
    save_csv(pl.DataFrame(hard_rows), cfg, "hard_negatives.csv")

    plots.hist(
        np.clip(pf["positives_outside_top30"].to_numpy(), 0, 10),
        cfg,
        "41_missed_positives.png",
        "Positives outside top-30 per feed (clipped at 10)",
        "positives outside top-30",
        bins=np.arange(0, 12) - 0.5,
        color=plots.PALETTE[2],
    )

    print("\nTop-k recall:")
    print(recall)
    print("\nWorst feeds:")
    print(worst.head(10))


if __name__ == "__main__":
    main()
