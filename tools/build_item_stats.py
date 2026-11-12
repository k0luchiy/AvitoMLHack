"""Build train-only item statistics (holdout table for train rows, full table for val/test).

    python tools/build_item_stats.py --holdout-from 40

Train rows must come from shards [:holdout_from] (data.train_files <= holdout_from).
"""
import argparse

from avito_rank.features.item_stats import build_item_stats


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--holdout-from", type=int, default=40)
    args = parser.parse_args()
    print(build_item_stats(args.holdout_from))


if __name__ == "__main__":
    main()
