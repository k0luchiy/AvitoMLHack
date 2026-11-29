"""Build H-067 itd1 item-dynamics cache (train holdout + val/test full).

    python tools/build_item_daily.py --until 2026-09-15 --train-from 2026-09-17
"""
import argparse

from avito_rank.features.item_daily import build_cache, build_item_daily


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--until", default="2026-09-15")
    parser.add_argument("--train-from", default="2026-09-17")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    build_item_daily(args.until)
    print(build_cache("itd1", args.until, args.train_from,
                      ("train", "val", "test"), args.workers))


if __name__ == "__main__":
    main()
