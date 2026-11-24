"""Item statistics from train impressions only (never from val/test).

Time-based holdout. Val (22-24.09) and test (26-29.09) only see train (06-19.09) from
the past, with a gap of several days; coverage of their candidates by train items is
65% (val) and 54% (test). A shard-based holdout would give train rows statistics from
the same days (93% coverage), and the model would learn to trust them far more than
val/test allow. So train rows are mirrored on val:

  until_<date>.parquet  built from train feeds before <date> (MSK); joined to train rows
                        from a later date only (data.train_from > <date>, checked at load);
                        with until=2026-09-15 and train_from=2026-09-17 the gap and the
                        coverage (61%) match val;
  full.parquet          built from all train feeds; joined to val and test rows.

Counts are normalised per million feeds of the window, so windows of different length
are comparable. Train positions are biased (production order), so a position-debiased
CTR and the mean production position are provided as well.
"""
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import polars as pl

from ..core.paths import work_dir
from ..loaders.reader import impression_files

MSK = timezone(timedelta(hours=3))
PRIOR_WEIGHT = 10.0
COLUMNS = ["it_n", "it_pos", "it_ctr", "it_ctr_debiased", "it_pos_mean", "it_top10"]


def msk_timestamp(day: str | date) -> int:
    """Unix seconds of 00:00 MSK of the given date (the competition's dates are MSK)."""
    day = date.fromisoformat(day) if isinstance(day, str) else day
    return int(datetime(day.year, day.month, day.day, tzinfo=MSK).timestamp())


def _position_base_rate(files: list[Path]) -> pl.DataFrame:
    return (
        pl.scan_parquet(files).select("pos", "target").explode(["pos", "target"])
        .group_by("pos").agg(pl.col("target").cast(pl.Float64).mean().alias("base_rate"))
        .collect(engine="streaming")
    )


def compute_stats(feeds: pl.LazyFrame, base: pl.DataFrame) -> pl.DataFrame:
    """feeds: raw train rows (item_id, target, pos as lists) -> one row per item_id."""
    n_feeds = feeds.select(pl.len()).collect(engine="streaming").item()
    rows = feeds.select("item_id", "target", "pos").explode(["item_id", "target", "pos"])
    prior = rows.select(pl.col("target").cast(pl.Float64).mean()).collect(engine="streaming").item()
    per_million = 1e6 / max(n_feeds, 1)
    return (
        rows.join(base.lazy(), on="pos", how="left")
        .group_by("item_id").agg(
            pl.len().cast(pl.Float64).alias("_n"),
            pl.col("target").cast(pl.Float64).sum().alias("_pos"),
            pl.col("base_rate").sum().alias("_expected"),
            pl.col("pos").cast(pl.Float32).mean().alias("it_pos_mean"),
            (pl.col("pos") < 10).cast(pl.Float32).mean().alias("it_top10"),
        ).with_columns(
            (pl.col("_n") * per_million).cast(pl.Float32).alias("it_n"),
            (pl.col("_pos") * per_million).cast(pl.Float32).alias("it_pos"),
            ((pl.col("_pos") + prior * PRIOR_WEIGHT) / (pl.col("_n") + PRIOR_WEIGHT)).cast(pl.Float32).alias("it_ctr"),
            ((pl.col("_pos") + 2.0) / (pl.col("_expected") + 2.0)).cast(pl.Float32).alias("it_ctr_debiased"),
        ).select("item_id", *COLUMNS)
        .collect(engine="streaming")
    )


def build_item_stats(until: str) -> Path:
    files = impression_files("train")
    out = work_dir() / "item_stats"
    out.mkdir(parents=True, exist_ok=True)
    base = _position_base_rate(files[-20:])
    feeds = pl.scan_parquet(files)
    compute_stats(feeds.filter(pl.col("timestamp") < msk_timestamp(until)), base) \
        .write_parquet(out / f"until_{until}.parquet")
    compute_stats(feeds, base).write_parquet(out / "full.parquet")
    return out


def item_stats_path(kind: str, until: str | None = None) -> Path:
    name = "full.parquet" if kind == "full" else f"until_{until}.parquet"
    path = work_dir() / "item_stats" / name
    if not path.exists():
        raise FileNotFoundError(f"{path}: run tools/build_item_stats.py first")
    return path


def item_stats_table(kind: str, until: str | None = None) -> pl.DataFrame:
    return pl.read_parquet(item_stats_path(kind, until))
