"""Blend of finished experiments (config key `blend`, H-018).

Scores of each member are standardised inside the feed (z-score: (s - mean) / std, a constant
feed gives 0) and averaged with fixed weights. Raw scores of different models are on different
scales, and averaging in-feed ranks creates ties that the official metric breaks against the
positives (see HYPOTHESES.md, "Приоритет серии 2"); z-scores keep the members' own resolution.

Members are experiments with saved predictions in $AVITO_WORK_DIR/runs/<id>/:
val_pred.parquet (written by tools/train.py) and test_pred.parquet (tools/predict.py).
Nothing is fitted on val: weights are part of the committed config.

    blend = dict(members=["E-...-item-stats", "E-...-more-feeds"], weights=None)  # None = equal
"""
import json
import time
from pathlib import Path

import numpy as np
import polars as pl
from loguru import logger

from ..core.config import Config
from ..core.paths import feature_dir, run_dir
from ..core.registry import HOOKS
from .runner import Runner, finish, prepare_run


def feed_zscore(score: pl.Expr) -> pl.Expr:
    std = score.std(ddof=0).over("feed_id")
    return pl.when(std > 0).then((score - score.mean().over("feed_id")) / std).otherwise(0.0)


def _members(blend_cfg) -> tuple[list[str], np.ndarray]:
    members = list(blend_cfg["members"])
    if len(members) < 2 or len(set(members)) != len(members):
        raise ValueError(f"blend.members: need at least two distinct experiments, got {members}")
    weights = blend_cfg.get("weights")
    weights = np.ones(len(members)) if weights is None else np.asarray(weights, dtype=np.float64)
    if len(weights) != len(members) or (weights < 0).any() or weights.sum() <= 0:
        raise ValueError("blend.weights: one non-negative weight per member, not all zero")
    return members, weights / weights.sum()


def blend_scores(split: str, blend_cfg, *, pred_name: str | None = None) -> pl.DataFrame:
    """feed_id, item_id, score: weighted mean of in-feed z-scores of the members' predictions."""
    members, weights = _members(blend_cfg)
    file_name = pred_name or blend_cfg.get("pred_name") or f"{split}_pred.parquet"
    frame, height = None, None
    for k, exp_id in enumerate(members):
        path = run_dir(exp_id) / file_name
        if not path.exists():
            raise FileNotFoundError(f"{path}: run tools/train.py / tools/predict.py for {exp_id} first")
        part = pl.read_parquet(path).select("feed_id", "item_id", pl.col("score").cast(pl.Float64).alias(f"s{k}"))
        if height is not None and part.height != height:
            raise ValueError(f"{exp_id}: {part.height} {split} rows, {members[0]} has {height}")
        height = part.height
        frame = part if frame is None else frame.join(part, on=["feed_id", "item_id"], how="inner")
    if frame.height != height:
        raise ValueError(f"blend members score different {split} rows")
    score = sum(float(w) * feed_zscore(pl.col(f"s{k}")) for k, w in enumerate(weights))
    return frame.select("feed_id", "item_id", score.alias("score"))


def train_blend(cfg: Config) -> dict:
    out, sink, _ = prepare_run(cfg)
    started = time.time()
    columns = ["feed_id", "item_id", "target", "hist_len"]
    val_frame = (pl.scan_parquet(feature_dir(cfg.data["feature_version"], "val") / "*.parquet")
                 .select(columns).collect().sort("feed_id", maintain_order=True))
    scores = blend_scores("val", cfg.blend)
    joined = val_frame.join(scores, on=["feed_id", "item_id"], how="left", maintain_order="left")
    if joined["score"].null_count():
        raise ValueError(f"blend: {joined['score'].null_count()} val rows have no score")
    runner = Runner(cfg, out, None, val_frame["target"].to_numpy(), val_frame["feed_id"].to_numpy(),
                    [HOOKS.build(h) for h in cfg.hooks])
    for hook in runner.hooks:
        hook.before_run(runner)
    runner.evaluate(0, lambda _: joined["score"].to_numpy())

    members, weights = _members(cfg.blend)

    def save(folder: Path):
        folder.mkdir(parents=True, exist_ok=True)
        meta = {"type": "blend", "members": members, "weights": weights.tolist()}
        (folder / "model.json").write_text(json.dumps(meta, indent=1))

    train_info = {"members": members, "weights": [round(float(w), 6) for w in weights]}
    finish(cfg, out, runner, val_frame, train_info, len(members), time.time() - started, save, None)
    logger.remove(sink)
    return runner.results
