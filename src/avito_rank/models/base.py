"""Model interface used by the runner and predictors."""
from pathlib import Path

import numpy as np


class RankingModel:
    """fit() must call runner.evaluate(step, predict_fn) periodically and honour runner.should_stop.
    After fit(), predict() must use the best step selected by the runner."""

    features: list[str]

    def fit(self, X: np.ndarray, y: np.ndarray, groups: np.ndarray, features: list[str], runner) -> None:
        raise NotImplementedError

    def predict(self, X: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def save(self, folder: Path) -> None:
        raise NotImplementedError

    @classmethod
    def load(cls, folder: Path) -> "RankingModel":
        raise NotImplementedError
