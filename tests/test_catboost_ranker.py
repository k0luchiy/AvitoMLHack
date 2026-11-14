"""H-008: CatBoost ranker trains through the runner protocol, keeps the best step, saves and loads."""
import numpy as np
import pytest

from avito_rank.core.config import load_config

cb = pytest.importorskip("catboost")

from avito_rank.models import CatBoostRanker, load_model  # noqa: E402


class FakeRunner:
    def __init__(self, X, y, best_at):
        self.val_X, self.best, self.should_stop, self.steps, self.best_at = X, {"step": 0}, False, [], best_at

    def evaluate(self, step, predict_fn):
        pred = predict_fn(self.val_X)
        assert len(pred) == len(self.val_X)
        self.steps.append(step)
        if step <= self.best_at:
            self.best = {"step": step}


def data(rng, feeds=60, size=10):
    X = rng.normal(size=(feeds * size, 3)).astype(np.float32)
    y = (X[:, 0] + 0.3 * rng.normal(size=len(X)) > 1.0).astype(np.int8)
    return X, y, np.full(feeds, size)


def test_fit_select_save_load(tmp_path):
    X, y, groups = data(np.random.default_rng(0))
    model = CatBoostRanker(params={"depth": 3, "thread_count": 2, "random_seed": 0, "verbose": 0},
                           num_boost_round=25, eval_every=10)
    runner = FakeRunner(X, y, best_at=20)
    model.fit(X, y, groups, ["a", "b", "c"], runner)
    assert runner.steps == [10, 20, 25]
    assert model.best_iteration == 20
    pred = model.predict(X)
    assert np.corrcoef(pred, X[:, 0])[0, 1] > 0.5  # learnt the signal
    model.save(tmp_path / "m")
    loaded = load_model(tmp_path / "m")
    assert isinstance(loaded, CatBoostRanker) and loaded.features == ["a", "b", "c"]
    assert loaded.model.tree_count_ == 20
    assert np.allclose(loaded.predict(X), pred)


def test_base_config_replaces_lgbm_model(tmp_path):
    from avito_rank.core.paths import REPO_ROOT
    cfg_path = tmp_path / "config.py"
    cfg_path.write_text(f'_base_ = ["{REPO_ROOT}/configs/_base_/lgbm.py", "{REPO_ROOT}/configs/_base_/catboost.py"]\n'
                        'experiment = dict(id="x")\n')
    cfg = load_config(cfg_path)
    assert cfg.model.type == "catboost_ranker"
    assert "objective" not in cfg.model.params and cfg.model.params.loss_function == "YetiRank"
    assert cfg.data.feature_version == "v1"
