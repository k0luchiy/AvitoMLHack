"""Build train-only user x category statistics (H-012): a table from train feeds before --until (MSK date)
for train rows, and a table from all train feeds for val/test.

    python tools/build_user_cat_stats.py --until 2026-09-15

Use with data.user_cat_stats=True; train rows must start at or after that date (checked at load).
See avito_rank.features.user_cat_stats.
"""
import argparse

from avito_rank.features.user_cat_stats import build_user_cat_stats


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--until", default="2026-09-15", help="MSK date, exclusive")
    args = parser.parse_args()
    print(build_user_cat_stats(args.until))


if __name__ == "__main__":
    main()
