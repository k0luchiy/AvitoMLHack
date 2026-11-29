"""Checkpoint/resume for the shared GBDT training path."""
import json
from pathlib import Path

import numpy as np
import pytest

from avito_rank.models.lgbm import LGBMRanker

PARAMS = {"objective": "lambdarank", "num_leaves": 7, "min_data_in_leaf": 5,
          "learning_rate": 0.1, "num_threads": 1, "seed": 1}


class FakeRunner:
    should_stop = False

    def __init__(self, run_dir: Path, Xval: np.ndarray):
        self.run_dir = run_dir
        self.Xval = Xval
        self.best = {"step": 0}
        self.best_pred = None
        self.evals_since_best = 0

    def evaluate(self, step, predict_fn):
        self.best = {"step": step}
        self.best_pred = predict_fn(self.Xval)
        self.evals_since_best = 0


def make_data(feeds=80, size=10, seed=0):
    rng = np.random.default_rng(seed)
    n = feeds * size
    X = rng.normal(size=(n, 2)).astype(np.float32)
    y = (X[:, 0] > 0).astype(np.int8)
    groups = np.full(feeds, size, dtype=np.int64)
    return X, y, groups


def test_lgbm_resume_continues_boosting_from_checkpoint(tmp_path):
    X, y, groups = make_data()
    Xval = X[:20]
    first = LGBMRanker(PARAMS, num_boost_round=20, eval_every=10)
    runner1 = FakeRunner(tmp_path / "run1", Xval)
    first.fit(X, y, groups, ["a", "b"], runner1)
    state = json.loads((tmp_path / "run1" / "checkpoints" / "step_000000020" / "state.json").read_text())
    assert state["step"] == 20
    assert sorted(p.name for p in (tmp_path / "run1" / "checkpoints").glob("step_*")) == [
        "step_000000010", "step_000000020"
    ]
    assert (tmp_path / "run1" / "checkpoints" / "best_step_000000020").exists()

    second = LGBMRanker(PARAMS, num_boost_round=40, eval_every=10)
    runner2 = FakeRunner(tmp_path / "run2", Xval)
    second.fit(X, y, groups, ["a", "b"], runner2,
               resume_path=tmp_path / "run1" / "checkpoints" / "step_000000020")
    state2 = json.loads((tmp_path / "run2" / "checkpoints" / "step_000000040" / "state.json").read_text())
    assert state2["step"] == 40
    assert second.booster.num_trees() == 40
    assert second.best_iteration == 40


def test_catboost_resume_continues_boosting_from_checkpoint(tmp_path):
    pytest.importorskip("catboost")
    from avito_rank.models.catboost_ranker import CatBoostRanker

    X, y, groups = make_data(feeds=40, size=8)
    Xval = X[:16]
    params = {"loss_function": "YetiRank", "depth": 2, "thread_count": 1,
              "random_seed": 0, "verbose": 0, "allow_writing_files": False}
    first = CatBoostRanker(params, num_boost_round=20, eval_every=10)
    first.fit(X, y, groups, ["a", "b"], FakeRunner(tmp_path / "cat1", Xval))
    state = json.loads((tmp_path / "cat1" / "checkpoints" / "step_000000020" / "state.json").read_text())
    assert state["step"] == 20
    assert sorted(p.name for p in (tmp_path / "cat1" / "checkpoints").glob("step_*")) == [
        "step_000000010", "step_000000020"
    ]
    assert (tmp_path / "cat1" / "checkpoints" / "best_step_000000020").exists()

    second = CatBoostRanker(params, num_boost_round=40, eval_every=10)
    second.fit(X, y, groups, ["a", "b"], FakeRunner(tmp_path / "cat2", Xval),
               resume_path=tmp_path / "cat1" / "checkpoints" / "step_000000020")
    state2 = json.loads((tmp_path / "cat2" / "checkpoints" / "step_000000040" / "state.json").read_text())
    assert state2["step"] == 40
    assert second.model.tree_count_ == 40
    assert second.best_iteration == 40
