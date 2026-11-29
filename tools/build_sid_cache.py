"""Build per-shard sid1 feature cache ($AVITO_WORK_DIR/features/sid1/{train,val,test}/XXXX.parquet).

    uv run python tools/build_sid_cache.py --splits val test train --workers 4
"""
import argparse
from pathlib import Path

from avito_rank.features.sid import build_cache


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--version", default="sid1")
    parser.add_argument("--until", default="2026-09-15")
    parser.add_argument("--train-from", default="2026-09-17")
    parser.add_argument("--train-files", type=int, default=0, help="0 = all train shards")
    parser.add_argument("--splits", nargs="+", default=["val", "test", "train"])
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--artifacts", type=Path, default=None, help="path to rq_kmeans_sid1.npz")
    args = parser.parse_args()

    out = build_cache(
        version=args.version,
        until=args.until,
        train_from=args.train_from,
        train_files=args.train_files,
        splits=tuple(args.splits),
        workers=args.workers,
        artifacts_path=args.artifacts,
    )
    print(out)


if __name__ == "__main__":
    main()
