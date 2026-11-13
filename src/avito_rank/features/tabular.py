"""Load cached per-candidate features into a training/eval table.

Order of operations per shard: read cache -> train date window (whole feeds) -> item
stats and stacked scores join -> in-feed context features (on the FULL feed) -> optional negative sampling
(train only). Sampling after context features keeps ranks/means identical to what
val/test see; stats are joined first so they can be context columns too.
"""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np
import polars as pl

from ..core.paths import feature_dir, run_dir
from .context import add_context
from .item_stats import item_stats_table, msk_timestamp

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


def _date_filter(data_cfg) -> pl.Expr | None:
    """Train feeds in [train_from, train_until) by MSK date; None = no restriction."""
    conditions = []
    if data_cfg.get("train_from"):
        conditions.append(pl.col("timestamp") >= msk_timestamp(data_cfg["train_from"]))
    if data_cfg.get("train_until"):
        conditions.append(pl.col("timestamp") < msk_timestamp(data_cfg["train_until"]))
    return pl.all_horizontal(conditions) if conditions else None


def stacked_scores(split: str, experiments: list[str]) -> pl.DataFrame | None:
    """Scores of earlier experiments as features (`data.stack_from`), column stack__<id>.
    Val: the run's val_pred.parquet (out-of-fold for CV runs); test: test_pred.parquet written by
    tools/predict.py. Train has no honest scores of a model trained on it, so stacking is val/test only."""
    if not experiments:
        return None
    if split == "train":
        raise ValueError("data.stack_from: no out-of-sample scores for train; use it with cv (with_train=False)")
    frame = None
    for exp_id in experiments:
        path = run_dir(exp_id) / f"{split}_pred.parquet"
        if not path.exists():
            raise FileNotFoundError(f"{path}: run tools/train.py / tools/predict.py for {exp_id} first")
        scores = pl.read_parquet(path).select("feed_id", "item_id", pl.col("score").cast(pl.Float32).alias(f"stack__{exp_id}"))
        frame = scores if frame is None else frame.join(scores, on=["feed_id", "item_id"], how="full", coalesce=True)
    return frame


def _load_shard(path, data_cfg, stats: pl.DataFrame | None, neg_per_feed: int, seed: int,
                dates: pl.Expr | None = None, stacked: pl.DataFrame | None = None) -> pl.DataFrame:
    frame = pl.read_parquet(path)
    if dates is not None:
        frame = frame.filter(dates)
    if stats is not None:
        frame = frame.join(stats, on="item_id", how="left", maintain_order="left").with_columns(
            pl.col("it_n", "it_pos").fill_null(0.0))  # unseen in the window = zero impressions
    if stacked is not None:
        frame = frame.join(stacked, on=["feed_id", "item_id"], how="left", maintain_order="left")
    if data_cfg.get("context", True):
        frame = add_context(frame, data_cfg.get("context_columns"))
    if neg_per_feed:
        noise = pl.Series("_r", np.random.default_rng(seed).random(len(frame)), dtype=pl.Float32)
        frame = frame.with_columns(noise).filter(
            (pl.col("target") == 1) | (pl.col("_r").rank("ordinal").over(["feed_id", "target"]) <= neg_per_feed)
        ).drop("_r")
    return frame


def load_table(split: str, data_cfg: dict, seed: int = 0, threads: int = 6) -> Table:
    is_train = split == "train"
    stacked = stacked_scores(split, list(data_cfg.get("stack_from") or []))
    folder = feature_dir(data_cfg["feature_version"], split)
    files = sorted(folder.glob("*.parquet"))
    if is_train and data_cfg.get("train_files"):
        files = files[: data_cfg["train_files"]]
    if not files:
        raise FileNotFoundError(f"No cached features in {folder}: run tools/build_features.py")

    stats = None
    if data_cfg.get("item_stats"):
        until = data_cfg["item_stats_until"]
        if is_train and (not data_cfg.get("train_from") or data_cfg["train_from"] < until):
            raise ValueError(f"item stats until {until}: train rows must start at or after it "
                             f"(data.train_from={data_cfg.get('train_from')}), else they see their own labels")
        stats = item_stats_table("until" if is_train else "full", until)

    neg = data_cfg.get("neg_per_feed", 0) if is_train else 0
    dates = _date_filter(data_cfg) if is_train else None
    with ThreadPoolExecutor(threads) as pool:
        parts = list(pool.map(lambda a: _load_shard(a[1], data_cfg, stats, neg, seed + a[0], dates, stacked),
                              enumerate(files)))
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
