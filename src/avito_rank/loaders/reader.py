"""Reading raw competition splits (one parquet row = one feed)."""
from pathlib import Path

import polars as pl

from ..core.paths import data_dir

SPLITS = ("train", "val", "test")

CANDIDATE_LISTS = ["item_id", "category_id", "f1", "f2", "f3", "f4", "f5", "item_id__embedding_idx"]
LABEL_LISTS = ["target", "pos"]  # target: train/val; pos: train only
HISTORY_LISTS = [
    "history__item_id", "history__category_id", "history__event_type",
    "history__event_source", "history__item_id__embedding_idx",
]


def impression_files(split: str) -> list[Path]:
    """Sorted parquet shards of a split. Train shards are random in time, so a prefix is a fair sample."""
    if split not in SPLITS:
        raise ValueError(split)
    files = sorted((data_dir() / split / "impressions").glob("*.parquet"))
    if not files:
        raise FileNotFoundError(f"No parquet files for {split} in {data_dir()}")
    return files


def scan_split(split: str, max_files: int = 0) -> pl.LazyFrame:
    files = impression_files(split)
    return pl.scan_parquet(files[:max_files] if max_files else files)


def explode_candidates(feeds: pl.DataFrame) -> pl.DataFrame:
    """Feed rows -> candidate rows, keeping feed-level keys. Lists are exploded jointly.
    Embedding indices are split-local, so they are dropped (never usable as features)."""
    keep = [c for c in CANDIDATE_LISTS if c != "item_id__embedding_idx"]
    lists = [c for c in keep + LABEL_LISTS if c in feeds.columns]
    keys = [c for c in ("feed_id", "timestamp", "user_id") if c in feeds.columns]
    return feeds.select(*keys, *lists).explode(lists)
