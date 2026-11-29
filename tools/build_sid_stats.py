"""Build hierarchical sid_stats, IQP_cat, and IQP_p1/sid_cf tables from train feeds.

    uv run python tools/build_sid_stats.py --until 2026-09-15

Writes:
  $AVITO_WORK_DIR/artifacts/sid1_until_2026-09-15.parquet  (for train >= 2026-09-17)
  $AVITO_WORK_DIR/artifacts/sid1_full.parquet              (for val and test)
"""
import argparse
from pathlib import Path

from avito_rank.features.sid import build_sid_stats


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--version", default="sid1")
    parser.add_argument("--until", default="2026-09-15", help="MSK date, exclusive: train holdout cutoff")
    parser.add_argument("--train-files", type=int, default=0, help="0 = all train shards")
    parser.add_argument("--artifacts", type=Path, default=None, help="path to rq_kmeans_sid1.npz")
    args = parser.parse_args()

    out_until, out_full = build_sid_stats(
        until=args.until,
        version=args.version,
        train_files=args.train_files,
        artifacts_path=args.artifacts,
    )
    print(out_until)
    print(out_full)


if __name__ == "__main__":
    main()
