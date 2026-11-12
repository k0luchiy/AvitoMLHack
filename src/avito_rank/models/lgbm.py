import json
from pathlib import Path

import lightgbm as lgb

from ..core.registry import MODELS
from .base import RankingModel


@MODELS.register("lgbm_ranker")
class LGBMRanker(RankingModel):
    """LightGBM with a ranking (lambdarank / rank_xendcg) or binary objective.
    Model selection uses the exact competition NDCG on val, computed by the runner."""

    def __init__(self, params: dict, num_boost_round: int = 3000, eval_every: int = 100,
                 categorical: tuple[str, ...] = ("category_id",)):
        self.params = {"verbose": -1, "metric": "None", **params}
        self.num_boost_round = num_boost_round
        self.eval_every = eval_every
        self.categorical = list(categorical)
        self.booster: lgb.Booster | None = None
        self.best_iteration: int | None = None

    def fit(self, X, y, groups, features, runner):
        self.features = list(features)
        ranking = self.params.get("objective") != "binary"
        dataset = lgb.Dataset(X, y, group=groups if ranking else None, feature_name=self.features,
                              categorical_feature=[c for c in self.categorical if c in self.features],
                              free_raw_data=True)

        def callback(env):
            step = env.iteration + 1
            if step % self.eval_every == 0 or step == self.num_boost_round:
                runner.evaluate(step, lambda data: env.model.predict(data, num_iteration=step))
                if runner.should_stop:
                    raise lgb.callback.EarlyStopException(runner.best["step"], [])

        self.booster = lgb.train(self.params, dataset, num_boost_round=self.num_boost_round, callbacks=[callback])
        self.best_iteration = runner.best["step"]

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

