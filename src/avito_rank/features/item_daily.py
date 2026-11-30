"""H-067: per-item activity dynamics over train days (holdout-safe).

The stat table is built either from feeds before ``until`` (joined to later train rows)
or from all train feeds (joined to val/test), exactly like ``item_stats``. Every feature
uses only past train labels/counts; no val/test row enters the aggregation.
"""
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import polars as pl

from ..core.paths import feature_dir, work_dir

COLUMNS = [
    "itd1_last", "itd1_n_last2", "itd1_n_prev2", "itd1_slope",
    "itd1_ctr_last2", "itd1_peak", "itd1_days", "itd1_n_total",
]
PRIOR = 5.0


def _day_expr() -> pl.Expr:
    # MSK day index from unix seconds.
    return ((pl.col("timestamp") + 3 * 3600) // 86400).alias("day")


def compute_daily(files: list[Path], cutoff: int | None = None) -> pl.DataFrame:
    """One row per item with daily activity dynamics, normalised per million feeds.

    ``cutoff`` is an exclusive timestamp: rows are filtered *inside* each shard (train
    shards are shuffled in time, so filtering whole files would leak later days).
    """
    if not files:
        raise ValueError("no train shards for itd1")
    frames = []
    n_feeds = 0
    for path in files:
        frame = pl.read_parquet(path, columns=["timestamp", "item_id", "target"])
        if cutoff is not None:
            frame = frame.filter(pl.col("timestamp") < cutoff)
        if not frame.height:
            continue
        n_feeds += frame.height
        frames.append(
            frame.with_columns(_day_expr())
            .explode(["item_id", "target"])
            .group_by("item_id", "day")
            .agg(
                pl.len().alias("cnt"),
                pl.col("target").cast(pl.Float64).sum().alias("pos"),
            )
        )
    if not frames:
        return pl.DataFrame(schema={"item_id": pl.Int64, **{c: pl.Float32 for c in COLUMNS}})
    # Train shards overlap in time; collapse the per-shard daily counts first.
    daily = pl.concat(frames).group_by("item_id", "day").agg(
        pl.col("cnt").sum(), pl.col("pos").sum()
    )
    window_end = int(daily["day"].max())
    per_million = 1e6 / max(n_feeds, 1)
    stats = daily.group_by("item_id").agg([
        pl.col("day").max().alias("_last"),
        pl.col("day").sort_by("cnt").last().alias("_peak"),
        pl.len().alias("itd1_days"),
        pl.col("cnt").sum().alias("_total"),
        pl.col("cnt").filter(pl.col("day") >= window_end - 1).sum().alias("_n_last2"),
        pl.col("cnt").filter((pl.col("day") >= window_end - 3)
                             & (pl.col("day") <= window_end - 2)).sum().alias("_n_prev2"),
        pl.col("pos").filter(pl.col("day") >= window_end - 1).sum().alias("_p_last2"),
    ]).with_columns([
        (window_end - pl.col("_peak")).cast(pl.Float32).alias("itd1_peak"),
        (window_end - pl.col("_last")).cast(pl.Float32).alias("itd1_last"),
        (pl.col("_n_last2") * per_million).cast(pl.Float32).alias("itd1_n_last2"),
        (pl.col("_n_prev2") * per_million).cast(pl.Float32).alias("itd1_n_prev2"),
        (pl.col("_total") * per_million).cast(pl.Float32).alias("itd1_n_total"),
        ((pl.col("_n_last2") - pl.col("_n_prev2"))
         / (pl.col("_n_last2") + pl.col("_n_prev2") + PRIOR)).cast(pl.Float32).alias("itd1_slope"),
        ((pl.col("_p_last2") + PRIOR * 0.02) / (pl.col("_n_last2") + PRIOR))
        .cast(pl.Float32).alias("itd1_ctr_last2"),
        pl.col("itd1_days").cast(pl.Float32),
    ]).select("item_id", *COLUMNS)
    return stats


def build_item_daily(until: str) -> Path:
    from ..loaders.reader import impression_files
    from .item_stats import msk_timestamp

    files = impression_files("train")
    out = work_dir() / "item_daily"
    out.mkdir(parents=True, exist_ok=True)
    cutoff = msk_timestamp(until)
    # The holdout is row-level: every train shard contains several days.
    compute_daily(files, cutoff).write_parquet(out / f"until_{until}.parquet")
    compute_daily(files).write_parquet(out / "full.parquet")
    return out


def _cache_job(job) -> tuple[str, float]:
    import time
    from ..loaders.reader import explode_candidates

    source, target, stats_path, from_ts = job
    started = time.time()
    frame = explode_candidates(pl.read_parquet(source, columns=["feed_id", "timestamp", "item_id"]))
    stats = pl.read_parquet(stats_path)
    joined = frame.join(stats, on="item_id", how="left")
    if from_ts is not None:
        joined = joined.with_columns([
            pl.when(pl.col("timestamp") >= from_ts).then(pl.col(c)).otherwise(None).alias(c)
            for c in COLUMNS
        ])
    tmp = Path(target).with_suffix(".tmp")
    joined.select("feed_id", "item_id", *COLUMNS).write_parquet(tmp)
    tmp.rename(target)
    return target, time.time() - started


def build_cache(version: str = "itd1", until: str = "2026-09-15",
                train_from: str = "2026-09-17", splits=("val", "test", "train"),
                workers: int = 4) -> Path:
    from ..loaders.reader import impression_files
    from .item_stats import msk_timestamp

    root = work_dir() / "item_daily"
    sources = {"until": root / f"until_{until}.parquet", "full": root / "full.parquet"}
    for path in sources.values():
        if not path.exists():
            raise FileNotFoundError(f"{path}: run tools/build_item_daily.py first")
    for split in splits:
        out = feature_dir(version, split)
        out.mkdir(parents=True, exist_ok=True)
        manifest = {"kind": "itd1", "version": version, "until": until,
                    "train_from": train_from, "columns": COLUMNS}
        (feature_dir(version, "train") / "_manifest.json").write_text(json.dumps(manifest, indent=1))
        files = impression_files(split)
        stats_path = sources["until" if split == "train" else "full"]
        from_ts = msk_timestamp(train_from) if split == "train" else None
        jobs = [(str(f), str(out / f"{i:04d}.parquet"), str(stats_path), from_ts)
                for i, f in enumerate(files) if not (out / f"{i:04d}.parquet").exists()]
        if jobs:
            with ThreadPoolExecutor(workers) as pool:
                list(pool.map(_cache_job, jobs))
    return feature_dir(version, "train").parent
