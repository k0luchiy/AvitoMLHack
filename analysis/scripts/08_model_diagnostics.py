"""08 — model diagnostics: importance, NDCG@k, positive rank, permutation, calibration."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import polars as pl
from sklearn.metrics import roc_auc_score, roc_curve

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from analysis.src import plots
from analysis.src.common import (
    bootstrap_ci,
    load_config,
    load_features,
    ndcg_at_k,
    save_csv,
)

from avito_rank.features.context import add_context
from avito_rank.models.lgbm import load_model


def ndcg_curve(y: np.ndarray, s: np.ndarray, ks: list[int]) -> dict[int, float]:
    order = np.lexsort((y, -s))
    ys = y[order]
    ideal = np.sort(y)[::-1]
    out = {}
    for k in ks:
        discounts = 1.0 / np.log2(np.arange(2, k + 2))
        dcg = float(np.dot(ys[:k], discounts[: len(ys[:k])]))
        idcg = float(np.dot(ideal[:k], discounts[: len(ideal[:k])]))
        out[k] = dcg / idcg if idcg > 0 else 1.0
    return out


def main() -> None:
    plots.setup_style()
    cfg = load_config()
    run_dir = cfg["runs_dir"] / cfg["model_run"]
    if not run_dir.exists():
        raise FileNotFoundError(run_dir)

    # 1. Feature importance from the training run.
    fi_raw = json.loads((run_dir / "feature_importance.json").read_text())
    if isinstance(fi_raw, dict):
        fi = pl.DataFrame({"feature": list(fi_raw), "gain": list(fi_raw.values())})
    else:
        fi = pl.DataFrame(
            [{"feature": x.get("feature"), "gain": x.get("gain", x.get("importance", 0))} for x in fi_raw]
        )
    fi = fi.sort("gain", descending=True)
    save_csv(fi, cfg, "feature_importance.csv")
    plots.bar(
        fi.head(25)["feature"].to_list(),
        fi.head(25)["gain"].to_list(),
        cfg,
        "33_feature_importance.png",
        "LightGBM feature importance (gain, full run)",
        "feature",
        "gain",
        horizontal=True,
        figsize=(9, 7),
        color=plots.PALETTE[0],
    )

    # 2. NDCG@k curves: model vs simple scores.
    scores = pl.read_parquet(run_dir / "val_pred.parquet")
    val = load_features(
        cfg,
        "val",
        columns=["feed_id", "item_id", "target", "f1", "f3", "cos", "dot", "h_max"],
    )
    df = val.join(scores, on=["feed_id", "item_id"], how="left", validate="1:1")
    if df["score"].null_count():
        raise ValueError("model scores do not cover val")

    ks = [1, 3, 5, 10, 20, 30, 50]
    score_cols = {"model": "score", "f1": "f1", "f3": "f3", "cos": "cos", "dot": "dot", "h_max": "h_max"}
    rows = []
    for name, col in score_cols.items():
        per_feed = {k: [] for k in ks}
        for _, part in df.group_by("feed_id", maintain_order=True):
            y = part["target"].to_numpy()
            s = part[col].fill_null(0).to_numpy()
            for k, v in ndcg_curve(y, s, ks).items():
                per_feed[k].append(v)
        for k in ks:
            vals = np.asarray(per_feed[k])
            lo, hi = bootstrap_ci(vals, n_boot=300, seed=cfg["seed"])
            rows.append({"score": name, "k": k, "ndcg": float(vals.mean()),
                         "ci95_low": lo, "ci95_high": hi, "feeds": len(vals)})
    # Random baseline.
    rng = np.random.default_rng(cfg["seed"])
    per_feed = {k: [] for k in ks}
    for _, part in df.group_by("feed_id", maintain_order=True):
        y = part["target"].to_numpy()
        s = rng.random(len(part))
        for k, v in ndcg_curve(y, s, ks).items():
            per_feed[k].append(v)
    for k in ks:
        vals = np.asarray(per_feed[k])
        lo, hi = bootstrap_ci(vals, n_boot=300, seed=cfg["seed"])
        rows.append({"score": "random", "k": k, "ndcg": float(vals.mean()),
                     "ci95_low": lo, "ci95_high": hi, "feeds": len(vals)})
    curve = pl.DataFrame(rows)
    save_csv(curve, cfg, "ndcg_at_k.csv")

    fig, ax = plots.plt.subplots(figsize=(8, 5))
    styles = {
        "model": ("-", 2.2),
        "f1": ("--", 1.4),
        "f3": ("-.", 1.4),
        "cos": (":", 1.6),
        "dot": ((0, (3, 2)), 1.4),
        "h_max": ((0, (1, 1)), 1.6),
        "random": ("--", 1.0),
    }
    for name in ["model", "h_max", "f1", "random", "f3"]:
        part = curve.filter(pl.col("score") == name).sort("k")
        style, width = styles.get(name, ("-", 1.2))
        ax.plot(part["k"], part["ndcg"], marker="o", markersize=3,
                linestyle=style, linewidth=width, label=name)
    ax.set_title("NDCG@k: model vs selected baselines")
    ax.set_xlabel("k")
    ax.set_ylabel("NDCG@k (mean over feeds)")
    ax.legend()
    plots.save(fig, cfg, "34_ndcg_at_k.png")

    # 3. Rank of the best positive.
    rank_rows = []
    for _, part in df.group_by("feed_id", maintain_order=True):
        y = part["target"].to_numpy()
        if y.sum() == 0:
            continue
        order = np.lexsort((y, -part["score"].to_numpy()))
        ys = y[order]
        first = int(np.argmax(ys)) + 1
        rank_rows.append({"feed_id": part["feed_id"][0], "first_positive_rank": first,
                          "n_cand": len(part), "n_pos": int(y.sum())})
    ranks = pl.DataFrame(rank_rows)
    save_csv(ranks, cfg, "positive_rank.csv")
    fig, ax = plots.plt.subplots(figsize=(8, 4))
    ax.hist(ranks["first_positive_rank"].to_numpy(), bins=60, cumulative=True,
            density=True, color=plots.PALETTE[0])
    ax.set_title("CDF of the rank of the best positive (model)")
    ax.set_xlabel("rank")
    ax.set_ylabel("cumulative share of feeds")
    plots.save(fig, cfg, "35_positive_rank_cdf.png")

    # 4. Score separation and ROC.
    auc = roc_auc_score(df["target"].to_numpy(), df["score"].to_numpy())
    sample = df.sample(n=min(200_000, df.height), seed=cfg["seed"], shuffle=True)
    fpr, tpr, _ = roc_curve(sample["target"].to_numpy(), sample["score"].to_numpy())
    fig, ax = plots.plt.subplots(figsize=(5, 5))
    ax.plot(fpr, tpr, color=plots.PALETTE[0])
    ax.plot([0, 1], [0, 1], "--", color="grey")
    ax.set_title(f"ROC curve, AUC={auc:.4f}")
    ax.set_xlabel("FPR")
    ax.set_ylabel("TPR")
    plots.save(fig, cfg, "36_roc_curve.png")

    fig, ax = plots.plt.subplots(figsize=(8, 4))
    for target, color in ((0, plots.PALETTE[2]), (1, plots.PALETTE[3])):
        x = df.filter(pl.col("target") == target)["score"].to_numpy()
        ax.hist(x, bins=80, density=True, alpha=0.5, label=f"target={target}", color=color)
    ax.set_title("Model score distribution by target")
    ax.set_xlabel("score")
    ax.set_ylabel("density")
    ax.legend()
    plots.save(fig, cfg, "37_score_distribution.png")

    # 5. Permutation importance for NDCG on a sample of feeds.
    val_ctx = add_context(load_features(cfg, "val"))
    model = load_model(run_dir / "model")
    feats = [f for f in model.features if f in val_ctx.columns]
    missing = sorted(set(model.features) - set(feats))
    if missing:
        print(f"warning: missing model features in cache: {missing[:10]}")
    feed_sample = (
        val_ctx.select("feed_id")
        .unique()
        .sample(n=min(3000, val_ctx.select("feed_id").unique().height),
                seed=cfg["seed"], shuffle=True)
    )
    part = val_ctx.filter(pl.col("feed_id").is_in(feed_sample["feed_id"].to_list()))
    X = part.select(feats).to_numpy().astype(np.float32)
    y = part["target"].to_numpy().astype(float)
    feed = part["feed_id"].to_numpy()
    feed_ids = np.unique(feed)
    base_scores = model.predict(X)

    base_rows = []
    for fid in feed_ids:
        mask = feed == fid
        base_rows.append(ndcg_at_k(y[mask], base_scores[mask]))
    base_ndcg = float(np.mean(base_rows))

    rng = np.random.default_rng(cfg["seed"])
    perm_rows = []
    for feat in fi.head(15)["feature"].to_list():
        if feat not in feats:
            continue
        j = feats.index(feat)
        original = X[:, j].copy()
        drops = []
        for _ in range(3):
            column = original.copy()
            for fid in feed_ids:
                mask = np.flatnonzero(feed == fid)
                column[mask] = original[rng.permutation(mask)]
            X[:, j] = column
            s = model.predict(X)
            vals = [ndcg_at_k(y[feed == fid], s[feed == fid]) for fid in feed_ids]
            drops.append(base_ndcg - float(np.mean(vals)))
        X[:, j] = original
        perm_rows.append({"feature": feat, "ndcg_base": base_ndcg,
                          "ndcg_permuted": base_ndcg - float(np.mean(drops)),
                          "drop": float(np.mean(drops)),
                          "drop_std": float(np.std(drops))})
    perm = pl.DataFrame(perm_rows).sort("drop", descending=True)
    save_csv(perm, cfg, "permutation_importance.csv")
    plots.bar(
        perm["feature"].to_list(),
        perm["drop"].to_list(),
        cfg,
        "38_permutation_importance.png",
        "Permutation importance for NDCG (3000 val feeds, 3 shuffles)",
        "feature",
        "NDCG drop",
        horizontal=True,
        figsize=(9, 6),
        color=plots.PALETTE[4],
    )

    save_csv(pl.DataFrame([{"metric": "roc_auc", "value": float(auc)}]), cfg, "model_auc.csv")
    print(f"\nROC AUC: {auc:.4f}")
    print(f"base NDCG on 3000 val feeds: {base_ndcg:.4f}")
    print("\nPermutation importance:")
    print(perm)


if __name__ == "__main__":
    main()
