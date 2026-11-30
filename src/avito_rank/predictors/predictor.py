"""Scoring a split with a trained model, using the same table construction as training."""
from pathlib import Path

import numpy as np
import polars as pl

from ..core.paths import run_dir
from ..features.tabular import load_table, pos_averaged
from ..models.ensemble import FoldEnsemble
from ..models.lgbm import load_model

_UNSPECIFIED = object()


def _base_scores(keys: pl.DataFrame, split: str, init_from: str, *, pred_name: str | None = None) -> pl.Series:
    path = run_dir(init_from) / (pred_name or f"{split}_pred.parquet")
    if not path.is_file():
        tool = "predict" if split == "test" else "train"
        raise FileNotFoundError(f"{path}: run tools/{tool}.py for {init_from} first")
    base = pl.read_parquet(path, columns=["feed_id", "item_id", "score"]).with_columns(pl.col("score").cast(pl.Float64))
    if base.height != keys.height:
        raise ValueError(f"{path}: expected {keys.height} base scores, got {base.height}")
    scores = keys.join(base, on=["feed_id", "item_id"], how="left", validate="1:1", maintain_order="left")["score"]
    if not scores.is_finite().fill_null(False).all():
        raise ValueError(f"{path}: missing or non-finite base scores for {split} candidates")
    return scores


def predict_split(model_dir: Path, split: str, data_cfg: dict, *, expected_init_from=_UNSPECIFIED) -> pl.DataFrame:
    model = load_model(model_dir)
    init_from = (model.init_from or None) if isinstance(model, FoldEnsemble) else None
    if expected_init_from is not _UNSPECIFIED and (expected_init_from or None) != init_from:
        raise ValueError(f"{model_dir}: expected cv.init_from={expected_init_from!r}, found {init_from!r}; "
                         "check the model and its run config.json")
    table = load_table(split, data_cfg)
    missing = set(model.features) - set(table.frame.columns)
    if missing:
        raise ValueError(f"Features missing in {split}: {sorted(missing)[:10]}")
    X = table.frame.select(pl.col(model.features).cast(pl.Float32)).to_numpy()
    predict = pos_averaged(model.predict, model.features, data_cfg)
    keys = table.keys
    base = _base_scores(keys, split, init_from) if init_from else None
    score = pl.Series("score", predict(X))
    return keys.with_columns(score + base if base is not None else score)


def predict_cv_oof(
    model_dir: Path,
    split: str,
    data_cfg: dict,
    cv_cfg: dict,
    *,
    expected_init_from=_UNSPECIFIED,
    pred_name: str | None = None,
) -> pl.DataFrame:
    """Out-of-fold scoring on val: each user's feeds are scored only by their held-out fold model."""
    from ..training.cv import user_folds

    model = load_model(model_dir)
    if not isinstance(model, FoldEnsemble):
        raise TypeError(f"{model_dir}: OOF prediction requires a FoldEnsemble")
    init_from = model.init_from or None
    if expected_init_from is not _UNSPECIFIED and (expected_init_from or None) != init_from:
        raise ValueError(f"{model_dir}: expected cv.init_from={expected_init_from!r}, found {init_from!r}")
    folds = int(cv_cfg.get("folds", len(model.models)))
    if folds != len(model.models):
        raise ValueError(f"{model_dir}: expected {folds} fold models, got {len(model.models)}")
    table = load_table(split, data_cfg)
    missing = set(model.features) - set(table.frame.columns)
    if missing:
        raise ValueError(f"Features missing in {split}: {sorted(missing)[:10]}")
    X = table.frame.select(pl.col(model.features).cast(pl.Float32)).to_numpy()
    fold = user_folds(table.frame["user_id"].to_numpy(), folds, int(cv_cfg.get("seed", 0)))
    pred = np.empty(len(X), dtype=np.float64)
    for k, fold_model in enumerate(model.models):
        mask = fold == k
        if mask.any():
            fn = pos_averaged(fold_model.predict, model.features, data_cfg)
            pred[mask] = fn(X[mask])
    keys = table.keys
    base = _base_scores(keys, split, init_from, pred_name=pred_name) if init_from else None
    score = pl.Series("score", pred)
    return keys.with_columns(score + base if base is not None else score)
