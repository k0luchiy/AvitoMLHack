"""CatBoost ranker (H-008): a second boosting family on the same features, for blending.

catboost is an optional extra (`uv sync --extra catboost`) and is imported lazily.
CatBoost has no per-iteration Python hook that can score the model being built, so the
model is trained for `num_boost_round` trees and the runner then scores truncated models
(`ntree_end=step`) every `eval_every` trees; the best step is kept (the same official val
NDCG selection as LightGBM). Early stopping hooks stop this scan, not the training.
"""
import copy
import json
import os
import shutil
import tempfile
from pathlib import Path

import numpy as np
from loguru import logger

from ..core.registry import MODELS
from .base import RankingModel


def _catboost():
    try:
        import catboost
    except ImportError as err:  # pragma: no cover - depends on the environment
        raise ImportError("catboost_ranker needs the `catboost` extra: uv sync --extra catboost") from err
    return catboost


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


@MODELS.register("catboost_ranker")
class CatBoostRanker(RankingModel):
    supports_resume = True

    def __init__(self, params: dict, num_boost_round: int = 2000, eval_every: int = 100):
        self.params = {"loss_function": "YetiRank", "verbose": 100, "allow_writing_files": False, **params}
        self.num_boost_round = num_boost_round
        self.eval_every = eval_every
        self.model = None
        self.best_iteration: int | None = None

    def fit(self, X, y, groups, features, runner, resume_path: Path | None = None, save_every: int = 0,
            keep_last: int = 2, save_best: bool = True):
        cb = _catboost()
        self.features = list(features)
        if keep_last < 1:
            raise ValueError("checkpoint.keep_last must be at least 1")
        start_step = 0
        current = None
        if resume_path is not None:
            resume_path = Path(resume_path)
            state = json.loads((resume_path / "state.json").read_text())
            if state.get("features") != self.features:
                raise ValueError("resume checkpoint features differ from the current config")
            start_step = int(state["step"])
            current = cb.CatBoost()
            current.load_model(str(resume_path / "model.cbm"))
            if state.get("best"):
                runner.best = state["best"]
            runner.evals_since_best = int(state.get("evals_since_best", 0))
            pred_path = resume_path / "best_pred.npy"
            if pred_path.exists():
                runner.best_pred = np.load(pred_path)
            logger.info(f"resume catboost: step {start_step}/{self.num_boost_round} from {resume_path}")
        group_id = np.repeat(np.arange(len(groups), dtype=np.int64), np.asarray(groups, dtype=np.int64))
        pool = cb.Pool(X, label=np.asarray(y, dtype=np.float32), group_id=group_id, feature_names=self.features)
        del group_id
        # Quantize in place before fit: the raw float copy (as large as X) is released early.
        pool.quantize(border_count=self.params.get("border_count", 254))

        run_dir = getattr(runner, "run_dir", None)
        checkpoint_root = (
            Path(run_dir) / "checkpoints" if run_dir is not None
            else Path(tempfile.mkdtemp(prefix="catboost-checkpoints-"))
        )

        def save_checkpoint(step, model, kind="step"):
            folder = checkpoint_root / f"{'best_' if kind == 'best' else ''}step_{step:09d}"
            folder.mkdir(parents=True, exist_ok=True)
            tmp = folder / "model.tmp.cbm"
            if kind == "best" and step < model.tree_count_:
                model = copy.deepcopy(model)
                model.shrink(ntree_end=step)
            model.save_model(str(tmp))
            os.replace(tmp, folder / "model.cbm")
            state = {
                "step": step,
                "best": _jsonable(runner.best),
                "evals_since_best": getattr(runner, "evals_since_best", 0),
                "features": self.features,
                "num_boost_round": self.num_boost_round,
            }
            (folder / "state.tmp").write_text(json.dumps(state, indent=1))
            os.replace(folder / "state.tmp", folder / "state.json")
            best_pred = getattr(runner, "best_pred", None)
            if best_pred is not None:
                np.save(folder / "best_pred.tmp.npy", best_pred)
                os.replace(folder / "best_pred.tmp.npy", folder / "best_pred.npy")
            if kind == "step":
                dirs = sorted(checkpoint_root.glob("step_*"),
                              key=lambda p: int(p.name.rsplit("_", 1)[-1]))
                for old in dirs[:-keep_last]:
                    shutil.rmtree(old, ignore_errors=True)
            elif save_best:
                for old in checkpoint_root.glob("best_step_*"):
                    if old != folder:
                        shutil.rmtree(old, ignore_errors=True)

        step = start_step
        init_model_path = (Path(resume_path) / "model.cbm") if resume_path is not None else None
        while step < self.num_boost_round:
            chunk = min(self.eval_every, self.num_boost_round - step)
            model = cb.CatBoost({**self.params, "iterations": chunk})
            if init_model_path is None:
                model.fit(pool)
            else:
                # Pass a path (not a model object): repeated object-based continuation in
                # CatBoost 1.2 can add more trees than requested after the second chunk.
                model.fit(pool, init_model=str(init_model_path))
            current = model
            new_step = int(model.tree_count_)
            if new_step <= step:
                raise RuntimeError(f"catboost continuation did not advance: {step} -> {new_step}")
            step = new_step
            previous = runner.best["step"]
            runner.evaluate(step, lambda data, model=current: self._raw_model(model, data))
            if save_best and runner.best["step"] != previous:
                save_checkpoint(runner.best["step"], current, kind="best")
            save_checkpoint(step, current)
            init_model_path = checkpoint_root / f"step_{step:09d}" / "model.cbm"
            if runner.should_stop:
                break
        del pool
        self.model = current
        self.best_iteration = runner.best["step"]
        if current is not None:
            save_checkpoint(step, current)
            if save_best:
                save_checkpoint(runner.best["step"], current, kind="best")

    def _raw_model(self, model, X, ntree_end=None):
        return model.predict(X, prediction_type="RawFormulaVal", ntree_end=ntree_end or 0,
                             thread_count=self.params.get("thread_count", -1))

    def _raw(self, X, ntree_end=None):
        return self._raw_model(self.model, X, ntree_end)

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
