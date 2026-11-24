"""Mean of fold models (a CV run, training/cv.py). Fold models are trained on different
val folds with the same config and stopped at the same step, so their raw scores are on
a comparable scale and a plain mean is used."""
import json
from pathlib import Path

import numpy as np

from ..core.registry import MODELS
from .base import RankingModel


@MODELS.register("cv_ensemble")
class FoldEnsemble(RankingModel):
    def __init__(self, models: list | None = None, features: list[str] | None = None, *,
                 init_from: str | None = None):
        self.models = models or []
        self.features = list(features or [])
        self.init_from = init_from

    def predict(self, X):
        # For init_from this is just the correction; the split predictor adds the keyed base score.
        return np.mean([model.predict(X) for model in self.models], axis=0)

    def save(self, folder: Path):
        folder.mkdir(parents=True, exist_ok=True)
        for k, model in enumerate(self.models):
            model.save(folder / f"fold_{k}")
        meta = {"type": "cv_ensemble", "folds": len(self.models), "features": self.features,
                "init_from": self.init_from}
        (folder / "model.json").write_text(json.dumps(meta, indent=1))

    @classmethod
    def load(cls, folder: Path):
        from .lgbm import load_model
        meta = json.loads((folder / "model.json").read_text())
        init_from = meta.get("init_from")
        if "init_from" not in meta:  # legacy CV runs stored this only in the run config
            config = folder.parent / "config.json"
            if config.is_file():
                init_from = (json.loads(config.read_text()).get("cv") or {}).get("init_from")
        return cls([load_model(folder / f"fold_{k}") for k in range(meta["folds"])], meta["features"],
                   init_from=init_from)
