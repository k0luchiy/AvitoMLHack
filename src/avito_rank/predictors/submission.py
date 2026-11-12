"""Submission writing and validation against sample_submission.parquet."""
from pathlib import Path

import numpy as np
import polars as pl

from ..core.paths import data_dir


def write_submission(scores: pl.DataFrame, path: Path, jitter: float = 1e-6, seed: int = 0) -> Path:
    """scores: feed_id, item_id, score. Tiny jitter breaks exact ties, which the metric resolves pessimistically."""
    noise = np.random.default_rng(seed).normal(0.0, jitter, len(scores)) if jitter else 0.0
    out = scores.select(
        pl.col("feed_id").cast(pl.Int32), pl.col("item_id").cast(pl.Int32),
        (pl.col("score").cast(pl.Float64) + noise).cast(pl.Float32).alias("score"),
    )
    validate_submission(out)
    path.parent.mkdir(parents=True, exist_ok=True)
    out.write_parquet(path)
    return path


def validate_submission(sub: pl.DataFrame | Path, sample: Path | None = None) -> dict:
    """Raises ValueError on any violation of the submission rules; returns a short summary."""
    if not isinstance(sub, pl.DataFrame):
        sub = pl.read_parquet(sub)
    sample = pl.read_parquet(sample or data_dir() / "sample_submission.parquet", columns=["feed_id", "item_id"])
    problems = []
    if sub.columns != ["feed_id", "item_id", "score"]:
        problems.append(f"columns {sub.columns}")
    expected = {"feed_id": pl.Int32, "item_id": pl.Int32, "score": pl.Float32}
    for col, dtype in expected.items():
        if col in sub.columns and sub.schema[col] != dtype:
            problems.append(f"{col} dtype {sub.schema[col]} != {dtype}")
    if sub.null_count().to_numpy().sum():
        problems.append("nulls present")
    if "score" in sub.columns and not sub["score"].is_finite().all():
        problems.append("non-finite scores")
    if sub.height != sample.height:
        problems.append(f"rows {sub.height} != {sample.height}")
    if sub.select("feed_id", "item_id").is_duplicated().any():
        problems.append("duplicate (feed_id, item_id)")
    missing = sample.join(sub, on=["feed_id", "item_id"], how="anti").height
    extra = sub.join(sample, on=["feed_id", "item_id"], how="anti").height
    if missing or extra:
        problems.append(f"{missing} missing pairs, {extra} extra pairs")
    constant = sub.group_by("feed_id").agg(pl.col("score").n_unique().alias("u")).filter(pl.col("u") == 1).height
    if constant:
        problems.append(f"{constant} feeds with constant score")
    if problems:
        raise ValueError("Invalid submission: " + "; ".join(problems))
    return {"rows": sub.height, "feeds": sub["feed_id"].n_unique()}
