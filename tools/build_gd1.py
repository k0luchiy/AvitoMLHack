"""Build the H-063 diffusion artifacts (item keys, train embedding map, E0, E1).

    python tools/build_gd1.py --step all --train-files 512
    python tools/build_gd1.py --step e1          # reuse items/E0 and the cf1 pairs

Artifacts go to $AVITO_WORK_DIR/covis/gd1/. The pair table is not rebuilt: E1 reuses
covis/cf1/pairs.parquet and degrees.parquet (the same table cf1 was built from).
"""
import argparse
from pathlib import Path

import numpy as np

from avito_rank.core.paths import work_dir
from avito_rank.features.covis import key_items
from avito_rank.features.gd1 import build_e0, build_e1, build_emb_map
from avito_rank.features.item_stats import msk_timestamp
from avito_rank.loaders.reader import impression_files


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--step", default="all", choices=["keys", "emb-map", "e0", "e1", "all"])
    parser.add_argument("--out", type=Path, default=None, help="artifact dir (default: work/covis/gd1)")
    parser.add_argument("--pairs", type=Path, default=None, help="cf1 pairs.parquet")
    parser.add_argument("--degrees", type=Path, default=None, help="cf1 degrees.parquet")
    parser.add_argument("--train-files", type=int, default=512)
    parser.add_argument("--train-from", default="2026-09-17")
    parser.add_argument("--until", default="2026-09-15")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    out = args.out or work_dir() / "covis" / "gd1"
    out.mkdir(parents=True, exist_ok=True)
    cf1 = work_dir() / "covis" / "cf1"
    pairs = args.pairs or cf1 / "pairs.parquet"
    degrees = args.degrees or cf1 / "degrees.parquet"

    if args.step in ("keys", "all"):
        keys = key_items(args.train_files, msk_timestamp(args.train_from),
                         splits=("val", "test", "train"))
        np.save(out / "items.npy", keys.to_numpy())
        print(f"items: {len(keys)} -> {out / 'items.npy'}")
    if args.step in ("emb-map", "all"):
        files = impression_files("train")[: args.train_files]
        build_emb_map(files, np.load(out / "items.npy"), out / "item_emb_idx.parquet", args.workers)
    if args.step in ("e0", "all"):
        build_e0(out / "item_emb_idx.parquet", out / "items.npy", out / "E0.npy")
    if args.step in ("e1", "all"):
        build_e1(out, args.until, pairs_path=pairs, degrees_path=degrees)
    print(out)


if __name__ == "__main__":
    main()
