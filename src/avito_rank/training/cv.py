"""Cross-validation on val (config key `cv`).

Val is collected like test: candidates were shown in a uniformly random order, so its
labels carry no position bias. Train was shown in the production order, and features
correlated with the production score are learned with a bias there (see
docs/architecture.md, "Проверенные факты"). CV lets a model learn from val labels while
still being evaluated on feeds it has not seen:

  * val users are split into `cv.folds` folds (a user's feeds stay in one fold);
  * fold k: fit on val feeds outside fold k (plus train rows if `cv.with_train`),
    predict fold k every `model.eval_every` steps;
  * out-of-fold (OOF) predictions are scored on the full val at every step and one best
    step is chosen for all folds -- the same single-scalar selection on val as in a
    regular run, so OOF NDCG is comparable with other experiments (and the paired
    bootstrap against the baseline works unchanged);
  * test is scored by the mean of the fold models at that step (models/ensemble.py).

    cv = dict(folds=5, seed=0, with_train=False)
"""
import time

import numpy as np
from loguru import logger

from ..core.config import Config
from ..core.registry import HOOKS, MODELS
from ..features.tabular import load_table
from .runner import Runner, finish, prepare_run


def user_folds(user_id: np.ndarray, folds: int, seed: int) -> np.ndarray:
    """Fold index per row; all rows of a user share a fold. Deterministic for (users, seed)."""
    users, inverse = np.unique(user_id, return_inverse=True)
    assignment = np.random.default_rng(seed).permutation(len(users)) % folds
    return assignment[inverse]


def group_sizes(feed: np.ndarray) -> np.ndarray:
    """Sizes of consecutive runs of equal feed ids (rows are sorted by feed)."""
    starts = np.r_[0, np.flatnonzero(feed[1:] != feed[:-1]) + 1]
    return np.diff(np.r_[starts, len(feed)])


class _FoldRecorder:
    """Stands in for the Runner inside a fold: records predictions of the held-out part."""

    def __init__(self, X: np.ndarray):
        self.X = X
        self.preds: dict[int, np.ndarray] = {}
        self.should_stop = False
        self.best = {"step": 0}

    def evaluate(self, step: int, predict_fn) -> dict:
        self.preds[step] = np.asarray(predict_fn(self.X), np.float32)
        self.best = {"step": step}
        return {}


class FoldModels:
    """Fold models of a finished CV run; saved as one ensemble (models/ensemble.py)."""

    def __init__(self, models: list, features: list[str]):
        self.models, self.features = models, features

    def save(self, folder):
        from ..models.ensemble import FoldEnsemble
        FoldEnsemble(self.models, self.features).save(folder)

    def feature_importance(self) -> dict[str, float]:
        total: dict[str, float] = {}
        for model in self.models:
            for name, gain in model.feature_importance().items():
                total[name] = total.get(name, 0.0) + gain / len(self.models)
        return dict(sorted(total.items(), key=lambda kv: -kv[1]))


def train_cv(cfg: Config) -> dict:
    out, sink, seed = prepare_run(cfg)
    cv = cfg.cv
    folds = int(cv.get("folds", 5))
    started = time.time()

    extra = None
    if cv.get("with_train", False):
        table = load_table("train", cfg.data, seed=seed, lean=True)
        extra = (table.X, table.y, table.groups, table.features)
        del table
    val = load_table("val", cfg.data)
    features = val.features
    if extra is not None and extra[3] != features:
        raise ValueError(f"Feature mismatch train/val: {set(extra[3]) ^ set(features)}")
    X, y, feed = val.X, val.y, val.feed
    fold = user_folds(val.frame["user_id"].to_numpy(), folds, int(cv.get("seed", 0)))
    logger.info(f"CV on val: {folds} folds by user, val {val.frame.shape}, {len(features)} features, "
                f"train rows added: {0 if extra is None else len(extra[1])}, loaded in {time.time() - started:.0f}s")

    fit_started = time.time()
    models, recorders = [], []
    for k in range(folds):
        fit_mask, held = fold != k, fold == k
        X_fit, y_fit, groups = X[fit_mask], y[fit_mask], group_sizes(feed[fit_mask])
        if extra is not None:
            X_fit = np.concatenate([extra[0], X_fit])
            y_fit = np.concatenate([extra[1], y_fit])
            groups = np.concatenate([extra[2], groups])
        recorder = _FoldRecorder(X[held])
        model = MODELS.build(cfg.model)
        model.fit(X_fit, y_fit, groups, features, recorder)
        del X_fit
        models.append(model)
        recorders.append(recorder)
        logger.info(f"fold {k}: fit on {int(fit_mask.sum()):,} val rows, held out {int(held.sum()):,}, "
                    f"{len(recorder.preds)} evaluations, {time.time() - fit_started:.0f}s")

    runner = Runner(cfg, out, None, y, feed, [HOOKS.build(h) for h in cfg.hooks])
    for hook in runner.hooks:
        hook.before_run(runner)
    steps = sorted(set.intersection(*(set(r.preds) for r in recorders)))
    for step in steps:
        oof = np.empty(len(y), np.float32)
        for k, recorder in enumerate(recorders):
            oof[fold == k] = recorder.preds[step]
        runner.evaluate(step, lambda _: oof.copy())
        if runner.should_stop:
            break
    best = runner.best["step"]
    for model in models:
        model.best_iteration = best
    fit_seconds = time.time() - fit_started

    train_info = {"rows": len(y), "feeds": len(np.unique(feed)), "positives": int(y.sum()), "folds": folds,
                  "train_rows_added": 0 if extra is None else len(extra[1])}
    del extra
    fold_models = FoldModels(models, features)
    finish(cfg, out, runner, val.frame, train_info, len(features), fit_seconds, fold_models.save,
           fold_models.feature_importance())
    logger.remove(sink)
    return runner.results
