"""Load cached per-candidate features into a training/eval table.

Order of operations per shard: read cache -> in-feed context features (on the FULL
feed) -> item stats join -> optional negative sampling (train only). Sampling after
context features keeps ranks/means identical to what val/test see.
"""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np
import polars as pl

from ..core.paths import feature_dir
from .context import add_context
from .item_stats import item_stats_table

KEYS = ["feed_id", "timestamp", "user_id", "item_id"]
LABELS = ["target", "pos"]
# Never model inputs: IDs (in train the item_id rank inside a feed correlates with
# the shown position, a train-only artifact), labels and timestamps.
NON_FEATURES = set(KEYS + LABELS + ["item_id__embedding_idx"])


@dataclass
class Table:
    frame: pl.DataFrame
    features: list[str]

    @property
    def X(self) -> np.ndarray:
        """Float32 matrix built in a single allocation (no extra copy: train X is several GB)."""
        return self.frame.select(pl.col(self.features).cast(pl.Float32)).to_numpy().astype(np.float32, copy=False)

    @property
    def y(self) -> np.ndarray | None:
        return self.frame["target"].to_numpy() if "target" in self.frame.columns else None

    @property
    def feed(self) -> np.ndarray:
        return self.frame["feed_id"].to_numpy()

    @property
    def groups(self) -> np.ndarray:
        return self.frame.group_by("feed_id", maintain_order=True).len()["len"].to_numpy()

    @property
    def keys(self) -> pl.DataFrame:
        return self.frame.select("feed_id", "item_id")


def _load_shard(path, data_cfg, stats: pl.DataFrame | None, neg_per_feed: int, seed: int) -> pl.DataFrame:
    frame = pl.read_parquet(path)
    if data_cfg.get("context", True):
        frame = add_context(frame, data_cfg.get("context_columns"))
    if stats is not None:
        frame = frame.join(stats, on="item_id", how="left")
    if neg_per_feed:
        noise = pl.Series("_r", np.random.default_rng(seed).random(len(frame)), dtype=pl.Float32)
        frame = frame.with_columns(noise).filter(
            (pl.col("target") == 1) | (pl.col("_r").rank("ordinal").over(["feed_id", "target"]) <= neg_per_feed)
        ).drop("_r")
    return frame


def load_table(split: str, data_cfg: dict, seed: int = 0, threads: int = 6) -> Table:
    is_train = split == "train"
    folder = feature_dir(data_cfg["feature_version"], split)
    files = sorted(folder.glob("*.parquet"))
    if is_train and data_cfg.get("train_files"):
        files = files[: data_cfg["train_files"]]
    if not files:
        raise FileNotFoundError(f"No cached features in {folder}: run tools/build_features.py")

    stats = None
    if data_cfg.get("item_stats"):
        holdout_from = data_cfg["item_stats_holdout_from"]
        if is_train and len(files) > holdout_from:
            raise ValueError(f"train_files={len(files)} overlaps item-stats shards from {holdout_from}")
        stats = item_stats_table("holdout" if is_train else "full", holdout_from)

    neg = data_cfg.get("neg_per_feed", 0) if is_train else 0
    with ThreadPoolExecutor(threads) as pool:
        parts = list(pool.map(lambda a: _load_shard(a[1], data_cfg, stats, neg, seed + a[0]), enumerate(files)))
    frame = pl.concat(parts, how="diagonal_relaxed").sort("feed_id", maintain_order=True)  # align by name

    excluded = set(NON_FEATURES)
    if data_cfg.get("pos_feature", False):
        # Position debiasing: train learns the effect of the shown position from real `pos`;
        # val/test never read `pos` (it is not there) and all candidates get one constant,
        # so the ranking reflects relevance "as if shown at that position".
        excluded.discard("pos")
        if not is_train:
            frame = frame.with_columns(pl.lit(data_cfg.get("pos_inference_value", 0), dtype=pl.Int16).alias("pos"))
    drop = set(data_cfg.get("drop_features", []))
    features = sorted(c for c in frame.columns if c not in excluded and c not in drop)
    return Table(frame, features)
