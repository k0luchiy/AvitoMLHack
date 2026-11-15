import argparse

import numpy as np
import polars as pl

from avito_rank.core.paths import work_dir
from avito_rank.loaders.embeddings import load_embeddings
from avito_rank.loaders.reader import scan_split


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--components", type=int, default=16)
    parser.add_argument("--sample", type=int, default=300_000)
    parser.add_argument("--max-files", type=int, default=40)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    items = (
        scan_split("train", args.max_files)
        .select("item_id", "item_id__embedding_idx")
        .explode(["item_id", "item_id__embedding_idx"])
        .filter(pl.col("item_id__embedding_idx") >= 0)
        .unique(subset="item_id", keep="first")
        .collect(engine="streaming")
    )
    if items.height > args.sample:
        items = items.sample(n=args.sample, seed=args.seed, shuffle=True)

    embeddings = load_embeddings("train")
    indices = items["item_id__embedding_idx"].to_numpy()
    x = embeddings[indices].astype(np.float32)
    x /= np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-6)

    mean = x.mean(axis=0)
    centered = x - mean
    _, singular, vt = np.linalg.svd(centered, full_matrices=False)
    components = vt[: args.components].astype(np.float32)
    variance = singular**2
    ratio = (variance / variance.sum())[: args.components].astype(np.float32)

    output = work_dir() / "features" / "embedding_pca_v1.npz"
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output,
        components=components,
        mean=mean.astype(np.float32),
        explained_variance_ratio=ratio,
        n_samples=np.int64(len(x)),
        seed=np.int64(args.seed),
    )
    print(output)
    print(f"components={len(components)} explained={ratio.sum():.4f} samples={len(x)}")


if __name__ == "__main__":
    main()
