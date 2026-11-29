import json
import os
from pathlib import Path

import lightgbm as lgb
import numpy as np
from loguru import logger

from ..core.registry import MODELS
from .base import RankingModel


def _jsonable(value):
    if isinstance(value, dict):
        return {k: _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    return value


@MODELS.register("lgbm_ranker")
class LGBMRanker(RankingModel):
    """LightGBM with a ranking (lambdarank / rank_xendcg) or binary objective.
    Model selection uses the exact competition NDCG on val, computed by the runner.

    `position_max` (lambdarank only): unbiased LambdaRank. The shown position of train rows
    (`pos`, clipped to `position_max`) goes to `Dataset(position=...)`; LightGBM learns one bias
    per position and divides it out of the gradients. Position is never a feature, val/test
    never need it."""

    supports_weights = True
    supports_init_score = True
    supports_resume = True

    def __init__(self, params: dict, num_boost_round: int = 3000, eval_every: int = 100,
                 categorical: tuple[str, ...] = ("category_id",), position_max: int | None = None):
        self.params = {"verbose": -1, "metric": "None", **params}
        self.num_boost_round = num_boost_round
        self.eval_every = eval_every
        self.categorical = list(categorical)
        self.position_max = position_max
        if position_max is not None and self.params.get("objective") != "lambdarank":
            raise ValueError("position_max (position-unbiased LambdaRank) needs objective='lambdarank'")
        self.booster: lgb.Booster | None = None
        self.best_iteration: int | None = None

    @property
    def needs_position(self) -> bool:
        return self.position_max is not None

    def fit(self, X, y, groups, features, runner, position=None, weight=None, init_score=None,
            resume_path: Path | None = None, save_every: int = 0):
        self.features = list(features)
        ranking = self.params.get("objective") != "binary"
        start_step = 0
        init_model = None
        if resume_path is not None:
            resume_path = Path(resume_path)
            state = json.loads((resume_path / "state.json").read_text())
            if state.get("features") != self.features:
                raise ValueError("resume checkpoint features differ from the current config")
            start_step = int(state["step"])
            init_model = lgb.Booster(model_file=str(resume_path / "booster.txt"))
            if state.get("best"):
                runner.best = state["best"]
            runner.evals_since_best = int(state.get("evals_since_best", 0))
            pred_path = resume_path / "best_pred.npy"
            if pred_path.exists():
                runner.best_pred = np.load(pred_path)
            logger.info(f"resume lgbm: step {start_step}/{self.num_boost_round} from {resume_path}")
        if self.needs_position:
            if position is None or len(position) != len(y):
                raise ValueError("position_max is set: fit() needs the train position of every row")
            position = np.minimum(np.asarray(position, dtype=np.int64), self.position_max).astype(np.int32)
        else:
            position = None
        if weight is not None and len(weight) != len(y):
            raise ValueError(f"weight has {len(weight)} rows, labels have {len(y)}")
        if init_score is not None and len(init_score) != len(y):
            raise ValueError(f"init_score has {len(init_score)} rows, labels have {len(y)}")
        dataset = lgb.Dataset(X, y, group=groups if ranking else None, weight=weight, init_score=init_score,
                              feature_name=self.features,
                              categorical_feature=[c for c in self.categorical if c in self.features],
                              position=position, free_raw_data=True)
        remaining = self.num_boost_round - start_step
        if remaining <= 0:
            self.booster = init_model
            self.best_iteration = runner.best["step"]
            return

        def save_checkpoint(step, booster):
            run_dir = getattr(runner, "run_dir", None)
            if run_dir is None:
                return
            folder = Path(run_dir) / "checkpoint"
            folder.mkdir(parents=True, exist_ok=True)
            tmp = folder / "booster.tmp"
            booster.save_model(str(tmp), num_iteration=step)
            os.replace(tmp, folder / "booster.txt")
            state = {
                "step": step,
                "best": _jsonable(runner.best),
                "evals_since_best": runner.evals_since_best,
                "features": self.features,
                "num_boost_round": self.num_boost_round,
            }
            (folder / "state.tmp").write_text(json.dumps(state, indent=1))
            os.replace(folder / "state.tmp", folder / "state.json")
            if runner.best_pred is not None:
                np.save(folder / "best_pred.tmp.npy", runner.best_pred)
                os.replace(folder / "best_pred.tmp.npy", folder / "best_pred.npy")

        def callback(env):
            # With init_model, LightGBM's env.iteration is already the absolute tree index.
            step = env.iteration + 1
            if step % self.eval_every == 0 or step == self.num_boost_round:
                runner.evaluate(step, lambda data: env.model.predict(data, num_iteration=step))
                if not save_every or step % save_every == 0:
                    save_checkpoint(step, env.model)
                if runner.should_stop:
                    raise lgb.callback.EarlyStopException(runner.best["step"], [])

        self.booster = lgb.train(self.params, dataset, num_boost_round=remaining,
                                 init_model=init_model, callbacks=[callback])
        self.best_iteration = runner.best["step"]
        save_checkpoint(start_step + remaining, self.booster)

    def predict(self, X):
        return self.booster.predict(X, num_iteration=self.best_iteration)

    def feature_importance(self) -> dict[str, float]:
        gain = self.booster.feature_importance("gain", iteration=self.best_iteration)
        return dict(sorted(zip(self.features, map(float, gain)), key=lambda kv: -kv[1]))

    def save(self, folder: Path):
        folder.mkdir(parents=True, exist_ok=True)
        self.booster.save_model(str(folder / "model.txt"), num_iteration=self.best_iteration)
        (folder / "model.json").write_text(json.dumps({"type": "lgbm_ranker", "features": self.features}, indent=1))

    @classmethod
    def load(cls, folder: Path):
        meta = json.loads((folder / "model.json").read_text())
        model = cls(params={})
        model.booster = lgb.Booster(model_file=str(folder / "model.txt"))
        model.features = meta["features"]
        model.best_iteration = None  # saved booster already truncated to the best iteration
        return model


def load_model(folder: Path) -> RankingModel:
    kind = json.loads((Path(folder) / "model.json").read_text())["type"]
    return MODELS.get(kind).load(Path(folder))

