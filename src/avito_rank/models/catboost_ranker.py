"""CatBoost ranker (H-008): a second boosting family on the same features, for blending.

catboost is an optional extra (`uv sync --extra catboost`) and is imported lazily.
CatBoost has no per-iteration Python hook that can score the model being built, so the
model is trained for `num_boost_round` trees and the runner then scores truncated models
(`ntree_end=step`) every `eval_every` trees; the best step is kept (the same official val
NDCG selection as LightGBM). Early stopping hooks stop this scan, not the training.
"""
import json
from pathlib import Path

import numpy as np

from ..core.registry import MODELS
from .base import RankingModel


def _catboost():
    try:
        import catboost
    except ImportError as err:  # pragma: no cover - depends on the environment
        raise ImportError("catboost_ranker needs the `catboost` extra: uv sync --extra catboost") from err
    return catboost


@MODELS.register("catboost_ranker")
class CatBoostRanker(RankingModel):
    def __init__(self, params: dict, num_boost_round: int = 2000, eval_every: int = 100):
        self.params = {"loss_function": "YetiRank", "verbose": 100, "allow_writing_files": False, **params}
        self.num_boost_round = num_boost_round
        self.eval_every = eval_every
        self.model = None
        self.best_iteration: int | None = None

    def fit(self, X, y, groups, features, runner):
        cb = _catboost()
        self.features = list(features)
        group_id = np.repeat(np.arange(len(groups), dtype=np.int64), np.asarray(groups, dtype=np.int64))
        pool = cb.Pool(X, label=np.asarray(y, dtype=np.float32), group_id=group_id, feature_names=self.features)
        del group_id
        # Quantize in place before fit: the raw float copy (as large as X) is released early.
        pool.quantize(border_count=self.params.get("border_count", 254))
        self.model = cb.CatBoost({**self.params, "iterations": self.num_boost_round})
        self.model.fit(pool)
        del pool
        trained = self.model.tree_count_
        steps = list(range(self.eval_every, trained + 1, self.eval_every))
        if not steps or steps[-1] != trained:
            steps.append(trained)
        for step in steps:
            runner.evaluate(step, lambda data, step=step: self._raw(data, step))
            if runner.should_stop:
                break
        self.best_iteration = runner.best["step"]

    def _raw(self, X, ntree_end=None):
        return self.model.predict(X, prediction_type="RawFormulaVal", ntree_end=ntree_end or 0,
                                  thread_count=self.params.get("thread_count", -1))

    def predict(self, X):
        return self._raw(X, self.best_iteration)

    def feature_importance(self) -> dict[str, float]:
        values = self.model.get_feature_importance(type="PredictionValuesChange")
        return dict(sorted(zip(self.features, map(float, values)), key=lambda kv: -kv[1]))

    def save(self, folder: Path):
        folder.mkdir(parents=True, exist_ok=True)
        if self.best_iteration and self.best_iteration < self.model.tree_count_:
            self.model.shrink(ntree_end=self.best_iteration)
        self.best_iteration = None  # the saved model is already truncated to the best step
        self.model.save_model(str(folder / "model.cbm"))
        (folder / "model.json").write_text(json.dumps({"type": "catboost_ranker", "features": self.features}, indent=1))

    @classmethod
    def load(cls, folder: Path):
        cb = _catboost()
        meta = json.loads((folder / "model.json").read_text())
        model = cls(params={})
        model.model = cb.CatBoost()
        model.model.load_model(str(folder / "model.cbm"))
        model.features = meta["features"]
        return model
