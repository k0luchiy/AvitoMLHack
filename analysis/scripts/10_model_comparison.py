"""10 — experiment leaderboard and model-vs-baseline comparison."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import polars as pl
from matplotlib.patches import Patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from analysis.src import plots
from analysis.src.common import (
    bootstrap_ci,
    load_config,
    load_features,
    ndcg_at_k,
    read_frontmatter,
    save_csv,
)


def main() -> None:
    plots.setup_style()
    cfg = load_config()

    # 1. Experiment summary from README frontmatter.
    rows = []
    repo = Path(__file__).resolve().parents[2]
    for readme in sorted((repo / "configs").glob("E-*/README.md")):
        fm = read_frontmatter(readme)
        if not fm:
            continue
        delta_ci = fm.get("delta_ci95")
        rows.append(
            {
                "experiment": fm.get("id", readme.parent.name),
                "status": fm.get("status"),
                "decision": fm.get("decision"),
                "owner": fm.get("owner"),
                "baseline": fm.get("baseline"),
                "val_ndcg": fm.get("val_ndcg"),
                "delta": fm.get("delta"),
                "delta_ci95": str(delta_ci) if delta_ci is not None else None,
                "public_ndcg": fm.get("public_ndcg"),
            }
        )
    experiments = pl.DataFrame(rows).with_columns(
        pl.col("val_ndcg").cast(pl.Float64, strict=False)
    ).sort("val_ndcg", descending=True)
    save_csv(experiments, cfg, "experiment_summary.csv")

    plot_df = experiments.filter(pl.col("val_ndcg").is_not_null()).sort("val_ndcg")
    colors = {
        "accepted": plots.PALETTE[3],
        "rejected": plots.PALETTE[2],
        "inconclusive": "#9E9E9E",
    }
    fig, ax = plots.plt.subplots(figsize=(10, 8))
    values = plot_df["val_ndcg"].to_list()
    ax.barh(
        plot_df["experiment"].to_list(),
        values,
        color=[colors.get(d, "#9E9E9E") for d in plot_df["decision"].to_list()],
    )
    for i, value in enumerate(values):
        ax.text(value + 0.0003, i, f"{value:.4f}", va="center", fontsize=7)
    ax.set_xlim(min(values) - 0.003, max(values) + 0.004)
    ax.set_title("Reported val NDCG by experiment (frontmatter)")
    ax.set_xlabel("val NDCG")
    ax.tick_params(axis="y", labelsize=7)
    ax.legend(
        handles=[
            Patch(color=colors["accepted"], label="accepted"),
            Patch(color=colors["inconclusive"], label="inconclusive"),
            Patch(color=colors["rejected"], label="rejected"),
        ],
        loc="lower right",
    )
    plots.save(fig, cfg, "42_experiment_leaderboard.png")

    # 2. Model vs simple scores at NDCG@30, paired bootstrap by feed.
    run_dir = cfg["runs_dir"] / cfg["model_run"]
    scores = pl.read_parquet(run_dir / "val_pred.parquet")
    val = load_features(
        cfg, "val", columns=["feed_id", "item_id", "target", "f1", "f3", "cos", "dot", "h_max"]
    )
    df = val.join(scores, on=["feed_id", "item_id"], how="left", validate="1:1")
    score_cols = {"model": "score", "f1": "f1", "f3": "f3", "cos": "cos", "dot": "dot", "h_max": "h_max"}

    per_feed = {}
    for name, col in score_cols.items():
        vals = {}
        for feed_key, part in df.group_by("feed_id", maintain_order=True):
            feed_id = feed_key[0] if isinstance(feed_key, tuple) else feed_key
            vals[feed_id] = ndcg_at_k(
                part["target"].to_numpy(), part[col].fill_null(0).to_numpy(), k=30
            )
        per_feed[name] = vals

    rows = []
    for name, vals in per_feed.items():
        lo, hi = bootstrap_ci(np.fromiter(vals.values(), dtype=float), n_boot=1000, seed=cfg["seed"])
        rows.append(
            {
                "score": name,
                "ndcg_at_30": float(np.mean(list(vals.values()))),
                "ci95_low": lo,
                "ci95_high": hi,
            }
        )
    comparison = pl.DataFrame(rows).sort("ndcg_at_30", descending=True)
    save_csv(comparison, cfg, "model_comparison.csv")

    deltas = []
    model_vals = per_feed["model"]
    for name, vals in per_feed.items():
        if name == "model":
            continue
        common = sorted(set(model_vals) & set(vals))
        delta = np.array([model_vals[f] - vals[f] for f in common])
        lo, hi = bootstrap_ci(delta, n_boot=1000, seed=cfg["seed"])
        deltas.append(
            {
                "baseline": name,
                "delta_mean": float(delta.mean()),
                "ci95_low": lo,
                "ci95_high": hi,
                "wins": int((delta > 0).sum()),
                "losses": int((delta < 0).sum()),
                "ties": int((delta == 0).sum()),
                "feeds": len(common),
            }
        )
    delta_df = pl.DataFrame(deltas).sort("delta_mean", descending=True)
    save_csv(delta_df, cfg, "bootstrap_deltas.csv")

    plots.bar(
        comparison["score"].to_list(),
        comparison["ndcg_at_30"].to_list(),
        cfg,
        "43_model_vs_baselines.png",
        "NDCG@30: model vs simple scores",
        "score",
        "NDCG@30",
        errors=[
            (comparison["ndcg_at_30"] - comparison["ci95_low"]).to_list(),
            (comparison["ci95_high"] - comparison["ndcg_at_30"]).to_list(),
        ],
        figsize=(8, 4),
        color=plots.PALETTE[0],
    )

    print("\nExperiments:")
    print(experiments.head(20))
    print("\nModel vs baselines @30:")
    print(comparison)
    print("\nPaired deltas:")
    print(delta_df)


if __name__ == "__main__":
    main()
