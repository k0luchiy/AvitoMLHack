"""Scoring a split with a trained model, using the same table construction as training."""
from pathlib import Path

import polars as pl

from ..features.tabular import load_table, pos_averaged
from ..models.lgbm import load_model


def predict_split(model_dir: Path, split: str, data_cfg: dict) -> pl.DataFrame:
    model = load_model(model_dir)
    table = load_table(split, data_cfg)
    missing = set(model.features) - set(table.frame.columns)
    if missing:
        raise ValueError(f"Features missing in {split}: {sorted(missing)[:10]}")
    X = table.frame.select(pl.col(model.features).cast(pl.Float32)).to_numpy()
    predict = pos_averaged(model.predict, model.features, data_cfg)
    return table.keys.with_columns(pl.Series("score", predict(X)))
