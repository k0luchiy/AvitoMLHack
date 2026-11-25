"""Build the gd1 candidate feature cache from the diffusion artifacts.

    python tools/build_gd1_cache.py --version gd1 --train-files 512

Reads $AVITO_WORK_DIR/covis/<artifact-version>/{items,E1_until,E1_full}.npy and writes
$AVITO_WORK_DIR/features/<version>/<split>/NNNN.parquet, one row per candidate.
"""
import argparse

from avito_rank.features.gd1 import build_cache


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--version", default="gd1")
    parser.add_argument("--artifact-version", default=None, help="default: same as --version")
    parser.add_argument("--until", default="2026-09-15")
    parser.add_argument("--train-from", default="2026-09-17")
    parser.add_argument("--train-files", type=int, default=0, help="0 = all train shards")
    parser.add_argument("--splits", nargs="+", default=["val", "test", "train"])
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    print(build_cache(args.version, args.until, args.train_from, args.train_files,
                      tuple(args.splits), args.workers, args.artifact_version))


if __name__ == "__main__":
    main()
