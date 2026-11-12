import numpy as np
import polars as pl
import pytest

from avito_rank.core.config import load_config
from avito_rank.loaders.embeddings import gather
from avito_rank.predictors.submission import validate_submission


def test_gather_masks_missing_rows():
    table = np.arange(12, dtype=np.int8).reshape(4, 3)
    rows, present = gather(table, [2, -1, 0])
    assert present.tolist() == [True, False, True]
    assert rows[1].tolist() == [0, 0, 0]  # not the last row of the table
    assert rows[0].tolist() == [6, 7, 8] and rows.dtype == np.float32


def test_config_inheritance_and_overrides(tmp_path):
    (tmp_path / "base.py").write_text("model = dict(type='x', params=dict(lr=0.1, depth=6))\nhooks = [1]\n")
    (tmp_path / "child.py").write_text("_base_ = ['base.py']\nmodel = dict(params=dict(lr=0.05))\n")
    cfg = load_config(tmp_path / "child.py", ["model.params.depth=8", "extra.name=abc"])
    assert cfg.model.type == "x" and cfg.model.params.lr == 0.05 and cfg.model.params.depth == 8
    assert cfg.hooks == [1] and cfg.extra.name == "abc"
    (tmp_path / "replace.py").write_text("_base_ = 'base.py'\nmodel = dict(_delete_=True, type='y')\n")
    assert load_config(tmp_path / "replace.py").model == {"type": "y"}


def test_submission_validator(tmp_path):
    sample = pl.DataFrame({"feed_id": [1, 1, 2, 2], "item_id": [10, 11, 20, 21]},
                          schema={"feed_id": pl.Int32, "item_id": pl.Int32})
    sample.with_columns(pl.lit(0.0, pl.Float32).alias("score")).write_parquet(tmp_path / "sample.parquet")
    good = sample.with_columns(pl.Series("score", [0.1, 0.2, 0.3, 0.4], dtype=pl.Float32))
    assert validate_submission(good, tmp_path / "sample.parquet") == {"rows": 4, "feeds": 2}
    with pytest.raises(ValueError, match="missing pairs"):
        validate_submission(good.with_columns(pl.Series("item_id", [10, 12, 20, 21], dtype=pl.Int32)),
                            tmp_path / "sample.parquet")
    with pytest.raises(ValueError, match="non-finite"):
        validate_submission(good.with_columns(pl.Series("score", [0.1, float("nan"), 0.3, 0.4], dtype=pl.Float32)),
                            tmp_path / "sample.parquet")
