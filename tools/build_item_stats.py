"""Build train-only item statistics: a table from train feeds before --until (MSK date)
for train rows, and a table from all train feeds for val/test.

    python tools/build_item_stats.py --until 2026-09-15

Train rows must then start at or after that date (data.train_from >= data.item_stats_until);
the loader checks it. See avito_rank.features.item_stats for why the holdout is by time.
"""
import argparse

from avito_rank.features.item_stats import build_item_stats


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--until", default="2026-09-15", help="MSK date, exclusive")
    args = parser.parse_args()
    print(build_item_stats(args.until))


if __name__ == "__main__":
    main()
