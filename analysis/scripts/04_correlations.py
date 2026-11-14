"""04 — correlations, target association, collinearity."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import polars as pl
from scipy import stats
from sklearn.feature_selection import mutual_info_classif

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from analysis.src import plots
from analysis.src.common import (
    cramers_v,
    load_config,
    load_features,
    save_csv,
    vif_table,
)

from avito_rank.features.context import add_context

EXCLUDE = {"feed_id", "timestamp", "user_id", "item_id", "target", "pos", "item_id__embedding_idx"}


def main() -> None:
    plots.setup_style()
    cfg = load_config()

    val = add_context(load_features(cfg, "val"))
    features = sorted(c for c in val.columns if c not in EXCLUDE)
    print(f"features: {len(features)}")

    sample_n = min(300_000, val.height)
    sample = val.sample(n=sample_n, seed=cfg["seed"], shuffle=True)
    X = sample.select(features).to_numpy().astype(np.float64)
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    y = sample["target"].to_numpy().astype(int)

    # Drop constant columns for the matrix.
    keep = [i for i in range(X.shape[1]) if np.nanstd(X[:, i]) > 0]
    kept_features = [features[i] for i in keep]
    Xk = X[:, keep]

    print("pearson matrix...")
    pearson = np.corrcoef(Xk, rowvar=False)
    print("spearman matrix...")
    spearman = stats.spearmanr(Xk).statistic

    def matrix_df(mat: np.ndarray) -> pl.DataFrame:
        data = {"feature": kept_features}
        for j, name in enumerate(kept_features):
            data[name] = mat[:, j].tolist()
        return pl.DataFrame(data)

    save_csv(matrix_df(pearson), cfg, "corr_pearson.csv")
    save_csv(matrix_df(spearman), cfg, "corr_spearman.csv")

    # Top off-diagonal pairs.
    pairs = []
    for i in range(len(kept_features)):
        for j in range(i + 1, len(kept_features)):
            pairs.append(
                {
                    "feature_a": kept_features[i],
                    "feature_b": kept_features[j],
                    "pearson": float(pearson[i, j]),
                    "spearman": float(spearman[i, j]),
                }
            )
    pair_df = pl.DataFrame(pairs).with_columns(
        pl.col("pearson").abs().alias("abs_pearson")
    ).sort("abs_pearson", descending=True)
    save_csv(pair_df, cfg, "corr_top_pairs.csv")

    # Target association on a larger sample.
    assoc_n = min(500_000, val.height)
    assoc_sample = val.sample(n=assoc_n, seed=cfg["seed"] + 1, shuffle=True)
    Xa = assoc_sample.select(features).to_numpy().astype(np.float64)
    Xa = np.nan_to_num(Xa, nan=0.0, posinf=0.0, neginf=0.0)
    ya = assoc_sample["target"].to_numpy().astype(int)
    rows = []
    for i, name in enumerate(features):
        x = Xa[:, i]
        if np.std(x) == 0:
            continue
        pr = stats.pearsonr(x, ya)
        sr = stats.spearmanr(x, ya)
        rows.append(
            {
                "feature": name,
                "pearson": float(pr.statistic),
                "pearson_p": float(pr.pvalue),
                "spearman": float(sr.statistic),
                "spearman_p": float(sr.pvalue),
            }
        )
    assoc = pl.DataFrame(rows).with_columns(
        pl.col("pearson").abs().alias("abs_pearson"),
        pl.col("spearman").abs().alias("abs_spearman"),
    ).sort("abs_pearson", descending=True)
    save_csv(assoc, cfg, "target_association.csv")

    # Mutual information.
    print("mutual information...")
    mi_n = min(200_000, val.height)
    mi_sample = val.sample(n=mi_n, seed=cfg["seed"] + 2, shuffle=True)
    Xm = mi_sample.select(features).to_numpy().astype(np.float64)
    Xm = np.nan_to_num(Xm, nan=0.0, posinf=0.0, neginf=0.0)
    ym = mi_sample["target"].to_numpy().astype(int)
    mi = mutual_info_classif(Xm, ym, random_state=cfg["seed"], discrete_features=False)
    mi_df = pl.DataFrame({"feature": features, "mutual_info": mi}).sort(
        "mutual_info", descending=True
    )
    save_csv(mi_df, cfg, "mutual_info.csv")

    # Cramér's V for categorical vs target.
    cat_v = cramers_v(val["category_id"].to_numpy(), val["target"].to_numpy())
    save_csv(
        pl.DataFrame(
            [
                {
                    "feature": "category_id",
                    "cramers_v": cat_v,
                    "n": val.height,
                }
            ]
        ),
        cfg,
        "cramers_v.csv",
    )

    # VIF on a sample.
    print("VIF...")
    vif = vif_table(val.select(features), features, sample=50_000, seed=cfg["seed"])
    save_csv(vif, cfg, "vif.csv")

    # Figures: top-40 by |pearson| heatmap.
    top = assoc.head(40)["feature"].to_list()
    idx = [kept_features.index(f) for f in top if f in kept_features]
    top = [kept_features[i] for i in idx]
    mat = pearson[np.ix_(idx, idx)]
    plots.heatmap(
        mat,
        top,
        cfg,
        "17_corr_heatmap_top40.png",
        "Pearson correlation, top-40 features by |corr(target)|",
        figsize=(14, 12),
        annot=False,
        cmap="RdBu_r",
    )

    top20 = assoc.head(20)
    plots.bar(
        top20["feature"].to_list(),
        top20["pearson"].to_list(),
        cfg,
        "18_target_correlation.png",
        "Top-20 features by |Pearson correlation| with target (val sample)",
        "feature",
        "Pearson r",
        horizontal=True,
        figsize=(9, 6),
        color=plots.PALETTE[0],
    )
    plots.bar(
        mi_df.head(20)["feature"].to_list(),
        mi_df.head(20)["mutual_info"].to_list(),
        cfg,
        "19_mutual_information.png",
        "Top-20 features by mutual information with target",
        "feature",
        "mutual information",
        horizontal=True,
        figsize=(9, 6),
        color=plots.PALETTE[3],
    )
    vif_plot = (
        vif.filter(
            ~(
                pl.col("feature").str.starts_with("cat_cnt")
                | pl.col("feature").str.starts_with("h_cnt")
            )
        )
        .head(20)
        .with_columns(pl.col("vif").clip(1.0, 1e12).log10().alias("log10_vif"))
    )
    plots.bar(
        vif_plot["feature"].to_list(),
        vif_plot["log10_vif"].to_list(),
        cfg,
        "20_vif.png",
        "Top-20 VIF excluding count families (val sample, log10 scale)",
        "feature",
        "log10(VIF)",
        horizontal=True,
        figsize=(9, 6),
        color=plots.PALETTE[2],
    )

    print("\nTop target associations:")
    print(assoc.head(20))
    print("\nTop VIF:")
    print(vif.head(10))


if __name__ == "__main__":
    main()
