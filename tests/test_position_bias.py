"""Position-unbiased LambdaRank (H-019): train `pos` reaches only the LightGBM loss."""
import numpy as np
import polars as pl
import pytest

from avito_rank.core.config import Config
from avito_rank.models.lgbm import LGBMRanker
from avito_rank.training import train

PARAMS = {"objective": "lambdarank", "num_leaves": 7, "min_data_in_leaf": 5, "learning_rate": 0.1,
          "num_threads": 1, "seed": 1}


class Recorder:
    should_stop = False

    def __init__(self):
        self.best = {"step": 0}

    def evaluate(self, step, predict_fn):
        self.best = {"step": step}


def biased_train(feeds=150, size=20, seed=0):
    """Clicks depend on relevance f1 AND a strong shown-position effect."""
    rng = np.random.default_rng(seed)
    n = feeds * size
    f1 = rng.normal(size=n).astype(np.float32)
    pos = np.tile(np.arange(size), feeds)
    examine = 1.0 / (1 + pos)
    target = ((rng.random(n) < examine) & (f1 > 0)).astype(np.int8)
    target[np.arange(feeds) * size] = 1
    return f1[:, None], target, np.full(feeds, size), pos


def test_position_changes_the_gradients_and_is_clipped():
    X, y, groups, pos = biased_train()
    plain = LGBMRanker(PARAMS, num_boost_round=20, eval_every=10)
    plain.fit(X, y, groups, ["f1"], Recorder())
    debiased = LGBMRanker(PARAMS, num_boost_round=20, eval_every=10, position_max=5)
    assert debiased.needs_position and not plain.needs_position
    debiased.fit(X, y, groups, ["f1"], Recorder(), position=pos)
    assert not np.allclose(plain.predict(X), debiased.predict(X))
    assert debiased.features == ["f1"]  # position is not a model input


def test_position_is_required_and_lambdarank_only():
    X, y, groups, _ = biased_train(feeds=10)
    with pytest.raises(ValueError, match="needs the train position"):
        LGBMRanker(PARAMS, num_boost_round=10, position_max=5).fit(X, y, groups, ["f1"], Recorder())
    with pytest.raises(ValueError, match="lambdarank"):
        LGBMRanker({**PARAMS, "objective": "rank_xendcg"}, position_max=5)


def write_split(folder, with_pos, seed):
    X, y, groups, pos = biased_train(feeds=60, seed=seed)
    n = len(y)
    feed = np.repeat(np.arange(len(groups)), groups)
    frame = pl.DataFrame({"feed_id": feed, "timestamp": np.zeros(n, np.int32), "user_id": feed % 7,
                          "item_id": np.arange(n), "f1": X[:, 0], "target": y})
    if with_pos:
        frame = frame.with_columns(pl.Series("pos", pos, dtype=pl.Int16))
    folder.mkdir(parents=True)
    frame.write_parquet(folder / "0000.parquet")


def test_runner_passes_train_positions_only_to_the_loss(tmp_path, monkeypatch):
    monkeypatch.setenv("AVITO_WORK_DIR", str(tmp_path))
    write_split(tmp_path / "features" / "t" / "train", with_pos=True, seed=0)
    write_split(tmp_path / "features" / "t" / "val", with_pos=False, seed=1)
    cfg = Config({
        "_path": str(tmp_path / "config.py"), "update_readme": False,
        "experiment": {"id": "E-test-posbias", "seed": 1, "baseline": ""},
        "data": {"feature_version": "t", "context": False, "neg_per_feed": 0},
        "model": {"type": "lgbm_ranker", "num_boost_round": 20, "eval_every": 10, "position_max": 10,
                  "params": PARAMS},
        "checkpoint": {"save_every": 10},
        "hooks": [{"type": "logger"}],
    })
    results = train(cfg)
    assert results["n_features"] == 1 and results["val"]["ndcg"] > 0.3  # f1 is informative
    assert (tmp_path / "runs" / "E-test-posbias" / "checkpoints" / "step_000000020" / "state.json").exists()
