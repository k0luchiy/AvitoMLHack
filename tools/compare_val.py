"""Paired bootstrap over val feeds between two saved val predictions (feed_id, item_id, score).

    python tools/compare_val.py A.parquet B.parquet [C.parquet ...]   # each vs the first

A path may also be an experiment id (its runs/<id>/val_pred.parquet). Used for evaluations that are not
a training run, e.g. H-025 (models rescored on val with statistics as stale as on test).
"""
import argparse
from pathlib import Path

import polars as pl

from avito_rank.core.paths import run_dir
from avito_rank.loaders.reader import scan_split
from avito_rank.metrics import ndcg, paired_bootstrap


def _scores(spec: str) -> pl.DataFrame:
    path = Path(spec) if spec.endswith(".parquet") else run_dir(spec) / "val_pred.parquet"
    return pl.read_parquet(path).select("feed_id", "item_id", pl.col("score").cast(pl.Float64))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("preds", nargs="+")
    args = parser.parse_args()
    if len(args.preds) < 2:
        parser.error("need at least two predictions")
    target = scan_split("val").select("feed_id", "item_id", "target").explode("item_id", "target").collect()
    frame = target
    for k, spec in enumerate(args.preds):
        part = _scores(spec).rename({"score": f"s{k}"})
        frame = frame.join(part, on=["feed_id", "item_id"], how="inner")
    if frame.height != target.height:
        raise ValueError(f"predictions cover {frame.height} of {target.height} val rows")
    feed, y = frame["feed_id"].to_numpy(), frame["target"].to_numpy()
    print(f"{ndcg(feed, frame['s0'].to_numpy(), y):.5f}  {args.preds[0]}")
    for k, spec in enumerate(args.preds[1:], 1):
        r = paired_bootstrap(feed, frame["s0"].to_numpy(), frame[f"s{k}"].to_numpy(), y)
        lo, hi = r["ci95"]
        print(f"{ndcg(feed, frame[f's{k}'].to_numpy(), y):.5f}  {spec}  delta {r['delta']:+.5f} [{lo:+.5f}, {hi:+.5f}]")


if __name__ == "__main__":
    main()
