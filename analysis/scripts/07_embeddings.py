"""07 — embedding space: norms, cosine vs target, PCA, nearest neighbours."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import polars as pl
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from analysis.src import plots
from analysis.src.common import load_config, load_features, save_csv
from scipy import stats


def load_memmap(cfg: dict, split: str):
    meta = json.loads((cfg["data_dir"] / split / "item_embeddings" / "data.meta").read_text())
    n, d = meta["shape"]
    arr = np.memmap(
        cfg["data_dir"] / split / "item_embeddings" / "data.memmap",
        dtype=meta["dtype"],
        mode="r",
        shape=(n, d),
        order=meta["order"],
    )
    return arr, meta


def item_vectors_with_categories(cfg: dict, n: int, seed: int):
    """Sample candidate items from val and gather their embeddings + category."""
    lf = pl.scan_parquet(
        [str(p) for p in sorted((cfg["data_dir"] / "val" / "impressions").glob("part-*.parquet"))]
    )
    cols = ["item_id", "category_id", "item_id__embedding_idx"]
    df = lf.select(*cols).explode(cols).collect(engine="streaming")
    df = df.filter(pl.col("item_id__embedding_idx") >= 0).sample(
        n=min(n, df.height), seed=seed, shuffle=True
    )
    emb, meta = load_memmap(cfg, "val")
    idx = df["item_id__embedding_idx"].to_numpy()
    vec = emb[idx].astype(np.float32)
    return df, vec


def main() -> None:
    plots.setup_style()
    cfg = load_config()

    # Norms and value statistics.
    stats_rows = []
    for split in ("train", "val", "test"):
        emb, meta = load_memmap(cfg, split)
        n = emb.shape[0]
        sample = cfg["embedding_sample"] if split == "train" else n
        if n > sample:
            idx = np.linspace(0, n - 1, sample, dtype=np.int64)
            x = emb[idx]
        else:
            x = emb[:]
        xf = x.astype(np.float32)
        norms = np.linalg.norm(xf, axis=1)
        q = np.quantile(norms, [0, 0.01, 0.5, 0.99, 1])
        vals = xf.ravel()[::50]
        stats_rows.append(
            {
                "split": split,
                "rows": n,
                "sample": sample,
                "dim": meta["shape"][1],
                "value_mean": float(vals.mean()),
                "value_std": float(vals.std()),
                "value_min": float(vals.min()),
                "value_max": float(vals.max()),
                "neg_share": float((vals < 0).mean()),
                "zero_share": float((vals == 0).mean()),
                "pos_share": float((vals > 0).mean()),
                "norm_min": float(q[0]),
                "norm_p01": float(q[1]),
                "norm_median": float(q[2]),
                "norm_p99": float(q[3]),
                "norm_max": float(q[4]),
                "zero_vector_share": float((norms == 0).mean()),
            }
        )
    emb_stats = pl.DataFrame(stats_rows)
    save_csv(emb_stats, cfg, "embedding_stats.csv")

    # User embedding norms.
    user_rows = []
    for split in ("train", "val", "test"):
        files = sorted((cfg["data_dir"] / split / "impressions").glob("part-*.parquet"))
        if split == "train":
            files = files[: cfg["train_shards"]]
        users = (
            pl.scan_parquet([str(p) for p in files])
            .select("user_embedding")
            .head(cfg["sample_feeds"])
            .collect(engine="streaming")
        )
        u = np.asarray(users["user_embedding"].to_list(), dtype=np.int8).astype(np.float32)
        norms = np.linalg.norm(u, axis=1)
        user_rows.append(
            {
                "split": split,
                "feeds": len(u),
                "norm_median": float(np.median(norms)),
                "norm_p01": float(np.quantile(norms, 0.01)),
                "norm_p99": float(np.quantile(norms, 0.99)),
                "zero_share": float((norms == 0).mean()),
            }
        )
    user_stats = pl.DataFrame(user_rows)
    save_csv(user_stats, cfg, "user_embedding_stats.csv")

    # Cosine / history similarity by target.
    val = load_features(cfg, "val", columns=["feed_id", "item_id", "target", "cos", "h_max"])
    for col, name in (("cos", "cosine_by_target.csv"), ("h_max", "history_cosine_by_target.csv")):
        rows = []
        for target in (0, 1):
            part = val.filter((pl.col("target") == target) & pl.col(col).is_not_nan())[col]
            x = part.to_numpy()
            q = np.quantile(x, [0.01, 0.1, 0.5, 0.9, 0.99])
            rows.append(
                {
                    "target": target,
                    "n": len(x),
                    "mean": float(x.mean()),
                    "p01": float(q[0]),
                    "p10": float(q[1]),
                    "median": float(q[2]),
                    "p90": float(q[3]),
                    "p99": float(q[4]),
                }
            )
        save_csv(pl.DataFrame(rows), cfg, name)

    # Figures for cosine distributions.
    fig, axes = plots.plt.subplots(1, 2, figsize=(12, 4))
    for ax, col, title in zip(
        axes, ["cos", "h_max"], ["User-item cosine", "Max cosine to history"]
    ):
        for target, color in ((0, plots.PALETTE[2]), (1, plots.PALETTE[3])):
            x = val.filter(pl.col("target") == target)[col].drop_nulls().to_numpy()
            ax.hist(x, bins=60, density=True, alpha=0.5, label=f"target={target}", color=color)
        ax.set_title(title)
        ax.set_xlabel(col)
        ax.set_ylabel("density")
        ax.legend()
    plots.save(fig, cfg, "30_cosine_by_target.png")

    # Item norms histogram.
    emb, _ = load_memmap(cfg, "val")
    norms = np.linalg.norm(emb[: min(2_000_000, emb.shape[0])].astype(np.float32), axis=1)
    plots.hist(norms, cfg, "29_embedding_norms.png", "Item embedding norms (val)", "L2 norm", bins=50)

    # PCA on candidate item vectors.
    items, vec = item_vectors_with_categories(cfg, cfg["pca_sample"], cfg["seed"])
    vec_n = vec / np.maximum(np.linalg.norm(vec, axis=1, keepdims=True), 1e-8)
    pca = PCA(n_components=2, random_state=cfg["seed"]).fit_transform(vec_n)
    cats = items["category_id"].to_numpy()
    top_cats = (
        items.group_by("category_id").len().sort("len", descending=True).head(8)["category_id"].to_list()
    )
    fig, ax = plots.plt.subplots(figsize=(8, 6))
    other = ~np.isin(cats, top_cats)
    ax.scatter(pca[other, 0], pca[other, 1], s=3, alpha=0.15, color="#B0B0B0", label="other")
    for i, cat in enumerate(top_cats):
        mask = cats == cat
        ax.scatter(pca[mask, 0], pca[mask, 1], s=3, alpha=0.5,
                   color=plots.PALETTE[i % len(plots.PALETTE)], label=str(cat))
    ax.set_title("PCA of item embeddings (val sample, colored by category)")
    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")
    ax.legend(markerscale=4, fontsize=8)
    plots.save(fig, cfg, "31_pca_item_embeddings.png")

    # Nearest-neighbour category purity.
    n_items = min(20_000, len(vec_n))
    base = vec_n[:n_items]
    nn = NearestNeighbors(n_neighbors=11, metric="cosine").fit(base)
    _, idx = nn.kneighbors(base[:1000])
    base_cats = cats[:n_items]
    purities = []
    for row in idx:
        neigh = base_cats[row[1:]]
        purities.append(float((neigh == base_cats[row[0]]).mean()))
    priors = np.array([(base_cats == c).mean() for c in np.unique(base_cats)])
    purity = pl.DataFrame(
        {
            "metric": ["mean_top10_same_category", "median_top10_same_category", "random_baseline"],
            "value": [float(np.mean(purities)), float(np.median(purities)), float((priors**2).sum())],
        }
    )
    save_csv(purity, cfg, "nn_category_purity.csv")
    plots.bar(
        purity["metric"].to_list(),
        purity["value"].to_list(),
        cfg,
        "32_nn_category_purity.png",
        "Nearest-neighbour category purity",
        "metric",
        "share",
        figsize=(8, 4),
        color=plots.PALETTE[3],
    )

    print("\nEmbedding stats:")
    print(emb_stats)
    print("\nUser stats:")
    print(user_stats)
    print("\nNN purity:")
    print(purity)


if __name__ == "__main__":
    main()
