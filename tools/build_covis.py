"""Build the co-visitation feature version (H-023): pairs (user, item) from train histories, then
per-shard features for val, test and the train window. Train rows see pairs of feeds before --until,
val/test of all train; train rows before --train-from are NaN. See avito_rank.features.covis.

    python tools/build_covis.py --version cf1 --until 2026-09-15 --train-from 2026-09-17 --train-files 170

Use it with data.extra_feature_versions=["cf1"] and data.train_from >= --train-from (checked at load).
"""
import argparse

from avito_rank.features.covis import build_cache


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--version", default="cf1")
    parser.add_argument("--until", default="2026-09-15", help="MSK date, exclusive: pairs for train rows")
    parser.add_argument("--train-from", default="2026-09-17", help="first MSK date of train rows with values")
    parser.add_argument("--train-files", type=int, default=170, help="train shards to cover (prefix)")
    parser.add_argument("--splits", nargs="+", default=["val", "test", "train"])
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    print(build_cache(args.version, args.until, args.train_from, args.train_files, tuple(args.splits), args.workers))


if __name__ == "__main__":
    main()
