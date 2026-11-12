"""Item statistics from train impressions only (never from val/test).

Two tables, both in $AVITO_WORK_DIR/item_stats/:
  holdout.parquet  built from train shards [holdout_from:]; joined to train rows taken
                   from shards [:holdout_from], so a row never sees its own label;
  full.parquet     built from all train shards; joined to val and test rows.
Train positions are biased (production order), so a position-debiased CTR is provided.
"""
from pathlib import Path

import polars as pl

from ..core.paths import work_dir
from ..loaders.reader import impression_files

PRIOR = 0.02


def _position_base_rate(files: list[Path]) -> pl.DataFrame:
    return (
        pl.scan_parquet(files).select("pos", "target").explode(["pos", "target"])
        .group_by("pos").agg(pl.col("target").cast(pl.Float64).mean().alias("base_rate")).collect()
    )


def _stats(files: list[Path], base: pl.DataFrame) -> pl.DataFrame:
    rows = (
        pl.scan_parquet(files).select("item_id", "target", "pos").explode(["item_id", "target", "pos"])
        .join(base.lazy(), on="pos", how="left")
    )
    return rows.group_by("item_id").agg(
        pl.len().cast(pl.Float32).alias("it_n"),
        pl.col("target").cast(pl.Float32).sum().alias("it_pos"),
        pl.col("base_rate").sum().alias("_expected"),
        pl.col("pos").cast(pl.Float32).mean().alias("it_pos_mean"),
    ).with_columns(
        ((pl.col("it_pos") + PRIOR * 10) / (pl.col("it_n") + 10)).cast(pl.Float32).alias("it_ctr"),
        ((pl.col("it_pos") + 2.0) / (pl.col("_expected") + 2.0)).cast(pl.Float32).alias("it_ctr_debiased"),
    ).drop("_expected").collect()


def build_item_stats(holdout_from: int) -> Path:
    files = impression_files("train")
    out = work_dir() / "item_stats"
    out.mkdir(parents=True, exist_ok=True)
    base = _position_base_rate(files[-20:])
    _stats(files[holdout_from:], base).write_parquet(out / f"holdout_from{holdout_from}.parquet")
    _stats(files, base).write_parquet(out / "full.parquet")
    return out


def item_stats_table(kind: str, holdout_from: int | None = None) -> pl.DataFrame:
    name = "full.parquet" if kind == "full" else f"holdout_from{holdout_from}.parquet"
    path = work_dir() / "item_stats" / name
    if not path.exists():
        raise FileNotFoundError(f"{path}: run tools/build_item_stats.py first")
    return pl.read_parquet(path)
