"""Fit 2-level RQ-KMeans semantic IDs strictly on unique train vectors.

    uv run python tools/fit_rq_kmeans.py
    uv run python tools/fit_rq_kmeans.py --max-items 1000000 --per-cat-target 20000 --seed 42

Saves $AVITO_WORK_DIR/artifacts/rq_kmeans_sid1.npz (centroids l1/l2, normalization flags, seed).
"""
import argparse
from pathlib import Path

from avito_rank.features.sid import fit_and_save_rq_kmeans, rq_kmeans_path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--version", default="sid1")
    parser.add_argument("--out", type=Path, default=None, help="output .npz (default: work/artifacts/rq_kmeans_<version>.npz)")
    parser.add_argument("--max-items", type=int, default=1_000_000)
    parser.add_argument("--per-cat-target", type=int, default=20_000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n-init", type=int, default=3)
    parser.add_argument("--max-iter", type=int, default=30)
    parser.add_argument("--train-files", type=int, default=0, help="0 = all train shards")
    parser.add_argument("--normalize-residual", action="store_true")
    parser.add_argument("--global-l2", action="store_true", help="fit shared [64, 128] L2 codebook instead of per-category")
    parser.add_argument("--backend", default="auto", choices=["auto", "torch", "numpy"])
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    out = fit_and_save_rq_kmeans(
        out_path=args.out or rq_kmeans_path(args.version),
        max_items=args.max_items,
        per_cat_target=args.per_cat_target,
        normalize_residual=args.normalize_residual,
        l2_per_category=not args.global_l2,
        seed=args.seed,
        n_init=args.n_init,
        max_iter=args.max_iter,
        train_files=args.train_files,
        backend=args.backend,
        device=args.device,
    )
    print(out)


if __name__ == "__main__":
    main()
