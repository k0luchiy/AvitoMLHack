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
from .item_stats import msk_timestamp

COLUMNS = [
    "itd1_last", "itd1_n_last2", "itd1_n_prev2", "itd1_slope",
    "itd1_ctr_last2", "itd1_peak", "itd1_days", "itd1_n_total",
]
PRIOR = 5.0


def _day_expr() -> pl.Expr:
    # MSK day index from unix seconds.
    return ((pl.col("timestamp") + 3 * 3600) // 86400).alias("day")


def compute_daily(files: list[Path]) -> pl.DataFrame:
    """One row per item with daily activity dynamics, normalised per million feeds."""
    if not files:
        raise ValueError("no train shards for itd1")
    n_feeds = sum(pl.read_parquet(f, columns=["feed_id"]).height for f in files)
    per_million = 1e6 / max(n_feeds, 1)
    frames = []
    for path in files:
        frame = (
            pl.scan_parquet(path)
            .select("timestamp", "item_id", "target")
            .with_columns(_day_expr())
            .explode(["item_id", "target"])
            .group_by("item_id", "day")
            .agg(
                pl.len().alias("cnt"),
                pl.col("target").cast(pl.Float64).sum().alias("pos"),
            )
        )
        frames.append(frame)
    daily = pl.concat([f.collect(engine="streaming") for f in frames])
    stats = daily.group_by("item_id").agg([
        pl.col("day").max().alias("_last"),
        pl.col("day").sort_by("cnt").last().alias("_peak"),
        pl.len().alias("itd1_days"),
        pl.col("cnt").sum().alias("_total"),
        pl.col("cnt").filter(pl.col("day") >= pl.col("day").max() - 1).sum().alias("_n_last2"),
        pl.col("cnt").filter((pl.col("day") >= pl.col("day").max() - 3)
                             & (pl.col("day") <= pl.col("day").max() - 2)).sum().alias("_n_prev2"),
        pl.col("pos").filter(pl.col("day") >= pl.col("day").max() - 1).sum().alias("_p_last2"),
    ]).with_columns([
        (pl.col("_last") - pl.col("_peak")).cast(pl.Float32).alias("itd1_peak"),
        (pl.col("_last").max() - pl.col("_last")).cast(pl.Float32).alias("itd1_last"),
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

    files = impression_files("train")
    out = work_dir() / "item_daily"
    out.mkdir(parents=True, exist_ok=True)
    cutoff = msk_timestamp(until)
    compute_daily([f for f in files if _first_timestamp(f) < cutoff]).write_parquet(
        out / f"until_{until}.parquet")
    compute_daily(files).write_parquet(out / "full.parquet")
    return out


def _first_timestamp(path: Path) -> int:
    return int(pl.read_parquet(path, columns=["timestamp"])["timestamp"].min())


def _cache_job(job) -> tuple[str, float]:
    import time
    started = time.time()
    from ..loaders.reader import explode_candidates

    source, target, stats_path, kind = job
    frame = explode_candidates(pl.read_parquet(source, columns=["feed_id", "item_id"]))
    stats = pl.read_parquet(stats_path)
    joined = frame.join(stats, on="item_id", how="left")
    tmp = Path(target).with_suffix(".tmp")
    joined.select("feed_id", "item_id", *COLUMNS).write_parquet(tmp)
    tmp.rename(target)
    return target, time.time() - started


def build_cache(version: str = "itd1", until: str = "2026-09-15",
                train_from: str = "2026-09-17", splits=("val", "test", "train"),
                workers: int = 4) -> Path:
    from ..loaders.reader import impression_files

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
        # The main v1 cache keeps every train shard name (0..511) and filters by date inside
        # the shard, so the extra version must use the same names/indexes.
        stats_path = sources["until" if split == "train" else "full"]
        jobs = [(str(f), str(out / f"{i:04d}.parquet"), str(stats_path), split)
                for i, f in enumerate(files) if not (out / f"{i:04d}.parquet").exists()]
        if jobs:
            with ThreadPoolExecutor(workers) as pool:
                list(pool.map(_cache_job, jobs))
    return feature_dir(version, "train").parent
