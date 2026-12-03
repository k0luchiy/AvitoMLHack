"""Training orchestration: config -> data -> model with hooks -> evaluation -> artifacts.

Artifacts go to $AVITO_WORK_DIR/runs/<experiment id>/ (config.json, train.log,
history.jsonl, model/, val_pred.parquet, results.json). A short results table is
written into the experiment README between the results markers.
"""
import json
import random
import subprocess
import time
from datetime import datetime
from pathlib import Path

import lightgbm as lgb
import numpy as np
import polars as pl
from loguru import logger

from .. import hooks as _hooks  # noqa: F401  (registers hooks)
from .. import models as _models  # noqa: F401  (registers models)
from ..core.config import Config
from ..core.paths import REPO_ROOT, run_dir
from ..core.registry import HOOKS, MODELS
from ..features.tabular import load_table, pos_averaged
from ..metrics import ndcg_per_feed, ndcg_report, paired_bootstrap
from ..tracking.hypotheses import update as update_hypotheses
from .report import update_readme
from .weights import (error_aware_weights, feed_weights, inversion_proxy_weights,
                      single_pos_weights, size_power_weights)


def git_state() -> dict:
    def run(*args):
        return subprocess.run(["git", *args], cwd=REPO_ROOT, capture_output=True, text=True).stdout.strip()

    return {"commit": run("rev-parse", "HEAD") or "unknown", "branch": run("rev-parse", "--abbrev-ref", "HEAD"),
            "dirty": bool(run("status", "--porcelain"))}


class Runner:
    def __init__(self, cfg: Config, out: Path, val_X: np.ndarray, val_y: np.ndarray, val_feed: np.ndarray, hooks,
                 predict_wrap=None, *, keep_last: bool = False):
        self.cfg, self.run_dir = cfg, out
        self.predict_wrap = predict_wrap  # e.g. averaging over inference positions (H-007)
        self.keep_last = keep_last
        self.val_X, self.val_y, self.val_feed = val_X, val_y, val_feed
        self.hooks = sorted(hooks, key=lambda h: h.priority)
        self.best = {"metric": -np.inf, "step": 0, "metrics": {}}
        self.best_pred: np.ndarray | None = None
        self.evals_since_best = 0
        self.should_stop = False
        self.git = git_state()
        self.started_at = datetime.now().isoformat(timespec="seconds")
        self.monitor = cfg.get("evaluation", {}).get("monitor", "ndcg")

    def evaluate(self, step: int, predict_fn) -> dict:
        pred = (self.predict_wrap(predict_fn) if self.predict_wrap else predict_fn)(self.val_X)
        metrics = ndcg_report(self.val_feed, pred, self.val_y)
        if self.keep_last or metrics[self.monitor] > self.best["metric"]:
            self.best = {"metric": metrics[self.monitor], "step": step, "metrics": metrics}
            self.best_pred = pred
            self.evals_since_best = 0
        else:
            self.evals_since_best += 1
        for hook in self.hooks:
            hook.after_eval(self, step, metrics)
        return metrics


def _slices(val: pl.DataFrame, per_feed: np.ndarray, feeds: np.ndarray, score: np.ndarray | None = None) -> dict:
    """H-055: fixed segment metrics — feed size, n_pos, history, top-30 recall and
    positive loss outside top-30. Segments are defined before any run, never tuned after."""
    agg = [pl.len().alias("size")]
    if "hist_len" in val.columns:
        agg.append(pl.col("hist_len").first().alias("hist"))
    else:
        agg.append(pl.lit(-1).alias("hist"))
    if "target" in val.columns:
        agg.append(pl.col("target").sum().alias("n_pos"))
    else:
        agg.append(pl.lit(1).alias("n_pos"))
    info = val.group_by("feed_id").agg(agg)
    frame = pl.DataFrame({"feed_id": feeds, "v": per_feed}).join(info, on="feed_id")

    if score is not None and "target" in val.columns:
        ranked = val.select("feed_id", "item_id").with_columns(pl.Series("score", np.asarray(score)))
        joined = val.select("feed_id", "item_id", "target").join(ranked, on=["feed_id", "item_id"])
        joined = joined.with_columns(
            pl.col("score").rank("ordinal", descending=True).over("feed_id").alias("rank")
        ).with_columns((pl.col("target") * (pl.col("rank") <= 30)).alias("hit"))
        rec = joined.group_by("feed_id").agg(
            pl.col("target").sum().alias("pos"), pl.col("hit").sum().alias("hits")
        )
        rec = rec.with_columns(
            pl.when(pl.col("pos") > 0).then(pl.col("hits") / pl.col("pos")).otherwise(1.0).alias("recall30"),
            (pl.col("pos") - pl.col("hits")).alias("miss30"),
        ).select("feed_id", "recall30", "miss30")
        frame = frame.join(rec, on="feed_id")
    else:
        frame = frame.with_columns(pl.lit(0.0).alias("recall30"), pl.lit(0).alias("miss30"))

    frame = frame.with_columns(
        pl.col("size").cut([20, 50, 100], labels=["5-20", "21-50", "51-100", "101-300"]).alias("feed_size"),
        pl.col("hist").cut([0, 63, 255], labels=["0", "1-63", "64-255", "256"]).alias("history"),
        pl.col("n_pos").cut([1, 2, 3], labels=["1", "2", "3", "4+"]).alias("n_pos_bin"),
    )
    out = {}
    for col in ("feed_size", "history", "n_pos_bin"):
        groups = {}
        for r in frame.group_by(col).agg(
            pl.col("v").mean().alias("ndcg"), pl.col("recall30").mean().alias("recall30"),
            pl.col("miss30").sum().alias("miss30"), pl.len().alias("n"),
        ).sort(col).iter_rows(named=True):
            groups[str(r[col])] = {
                "ndcg": round(r["ndcg"], 5), "recall30": round(r["recall30"], 5),
                "miss30": int(r["miss30"]), "feeds": r["n"],
            }
        out[col] = groups
    return out


def _save_results(out: Path, results: dict, readme: Path | None) -> None:
    (out / "results.json").write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n")
    if readme is not None:
        update_readme(readme, results, out)
        update_hypotheses(REPO_ROOT)


def prepare_run(cfg: Config) -> tuple[Path, int, int]:
    """Run folder (refusing to overwrite a kept result), log sink, config dump, seeds."""
    out = run_dir(cfg.experiment.id)
    if out.exists() and any(out.iterdir()) and not cfg.get("overwrite", False):
        raise FileExistsError(f"{out} exists; pass --set overwrite=true or change experiment.id")
    out.mkdir(parents=True, exist_ok=True)
    sink = logger.add(out / "train.log")
    cfg.dump(out / "config.json")
    seed = int(cfg.experiment.get("seed", 0))
    random.seed(seed)
    np.random.seed(seed)
    return out, sink, seed


def _latest_checkpoint_dir(folder: Path) -> Path | None:
    dirs = sorted(
        (p for p in folder.glob("step_*") if (p / "state.json").exists()),
        key=lambda p: int(p.name.rsplit("_", 1)[-1]),
    )
    if dirs:
        return dirs[-1]
    best = sorted(
        (p for p in folder.glob("best_step_*") if (p / "state.json").exists()),
        key=lambda p: int(p.name.rsplit("_", 1)[-1]),
    )
    return best[-1] if best else None


def _resolve_checkpoint_dir(value: str | Path | None) -> Path | None:
    """Resolve a resume checkpoint directory from a path, run directory or experiment ID."""
    if not value:
        return None
    candidate = Path(value)
    if candidate.is_dir():
        if (candidate / "state.json").exists():
            return candidate
        for name in ("checkpoints", "checkpoint"):
            nested = candidate / name
            if nested.is_dir():
                found = _latest_checkpoint_dir(nested)
                if found is not None:
                    return found
    if candidate.is_file() and candidate.name == "state.json":
        return candidate.parent
    nested = run_dir(str(value)) / "checkpoints"
    found = _latest_checkpoint_dir(nested) if nested.is_dir() else None
    if found is not None:
        return found
    legacy = run_dir(str(value)) / "checkpoint"
    if (legacy / "state.json").exists():
        return legacy
    raise FileNotFoundError(
        f"resume checkpoint not found for {value!r}: expected checkpoints/step_*/state.json in its run directory"
    )


def _group_sizes(feed: np.ndarray) -> np.ndarray:
    """Sizes of consecutive row runs in an array sorted by feed."""
    if len(feed) == 0:
        return np.array([], dtype=np.int64)
    changes = np.flatnonzero(feed[1:] != feed[:-1]) + 1
    return np.diff(np.r_[0, changes, len(feed)])


def _oof_train_weights(cfg: Config, X: np.ndarray, y: np.ndarray, feed: np.ndarray, seed: int) -> np.ndarray:
    """H-056: OOF base scores on train -> per-feed NDCG loss -> row weights (no val leakage)."""
    rcfg = cfg.data
    folds = int(rcfg.get("oof_folds", 5))
    rounds = int(rcfg.get("oof_rounds", 100))
    ids = np.unique(feed)
    assignment = np.random.default_rng(seed + 777).permutation(len(ids)) % folds
    feed_fold = dict(zip(ids, assignment))
    row_fold = np.array([feed_fold[int(f)] for f in feed], np.int8)
    oof = np.zeros(len(y), np.float32)
    params = {**dict(cfg.model.params), "verbose": -1, "metric": "None", "seed": seed}
    for k in range(folds):
        fit, held = row_fold != k, row_fold == k
        if not held.any():
            continue
        dataset = lgb.Dataset(X[fit], label=y[fit], group=_group_sizes(feed[fit]), free_raw_data=True)
        model = lgb.train(params, dataset, num_boost_round=rounds)
        oof[held] = model.predict(X[held])
    feed_ids, ndcg = ndcg_per_feed(feed, oof, y)
    feed_loss = 1.0 - ndcg
    w_feed = error_aware_weights(
        feed_loss, float(rcfg.get("error_weight_alpha", 1.0)), float(rcfg.get("error_weight_top_q", 0.2))
    )
    feed_w = dict(zip(feed_ids.tolist(), w_feed.tolist()))
    return np.array([feed_w[int(f)] for f in feed], np.float64)


def train(cfg: Config) -> dict:
    if cfg.get("residual") is not None:
        raise NotImplementedError(
            "This experiment requires pairwise Solo residual training. "
            "The residual trainer is not available in this revision."
        )
    if cfg.get("posthoc_router"):
        from .posthoc_router import train_posthoc_router
        return train_posthoc_router(cfg)
    if cfg.get("wild_guess"):
        from .wild_guess import train_wild_guess
        return train_wild_guess(cfg)
    if cfg.get("topk"):
        from .topk import train_topk
        return train_topk(cfg)
    if cfg.get("uncertainty_v5"):
        from .uncertainty_v5 import train_uncertainty_v5
        return train_uncertainty_v5(cfg)
    if cfg.get("uncertainty_v4"):
        from .uncertainty_v4 import train_uncertainty_v4
        return train_uncertainty_v4(cfg)
    if cfg.get("risk"):
        from .risk import train_risk
        return train_risk(cfg)
    if cfg.get("uncertainty_v2"):
        from .uncertainty_v2 import train_uncertainty_v2
        return train_uncertainty_v2(cfg)
    if cfg.get("uncertainty"):
        from .uncertainty import train_uncertainty
        return train_uncertainty(cfg)
    if cfg.get("cv"):
        from .cv import train_cv
        return train_cv(cfg)
    if cfg.get("blend"):
        from .blend import train_blend
        return train_blend(cfg)
    if cfg.get("tabm"):
        from .tabm import train_tabm
        return train_tabm(cfg)
    if cfg.get("tournament"):
        from .tournament import train_tournament
        return train_tournament(cfg)
    if cfg.get("nn"):
        from .nn import train_nn  # torch: extra `nn`
        return train_nn(cfg)
    out, sink, seed = prepare_run(cfg)
    started = time.time()

    # Peak memory: the train matrix is built shard by shard (lean load), so the feature frame
    # and the matrix never coexist; val is loaded after the train frame is released.
    train_table = load_table("train", cfg.data, seed=seed, lean=True)
    features = train_table.features
    train_shape = train_table.frame.shape
    X, y, groups = train_table.X, train_table.y, train_table.groups
    train_info = {"rows": len(y), "feeds": len(groups), "positives": int(y.sum())}
    model = MODELS.build(cfg.model)
    checkpoint_cfg = cfg.get("checkpoint", {}) or {}
    resume_dir = _resolve_checkpoint_dir(checkpoint_cfg.get("resume_from"))
    if resume_dir is not None and not getattr(model, "supports_resume", False):
        raise ValueError(f"{type(model).__name__} does not support checkpoint resume")
    # Position-unbiased loss: shown position of train rows feeds only the gradients, never X (AGENTS.md §8).
    fit_kwargs = {"position": train_table.frame["pos"].to_numpy()} if getattr(model, "needs_position", False) else {}
    if getattr(model, "supports_resume", False):
        keep_last = int(checkpoint_cfg.get("keep_last", 2))
        if keep_last < 1:
            raise ValueError("checkpoint.keep_last must be at least 1")
        fit_kwargs["resume_path"] = resume_dir
        fit_kwargs["save_every"] = int(checkpoint_cfg.get("save_every", 0))
        fit_kwargs["keep_last"] = keep_last
        fit_kwargs["save_best"] = bool(checkpoint_cfg.get("save_best", True))
    if mode := cfg.data.get("feed_weight"):
        if not getattr(model, "supports_weights", False):
            raise ValueError(f"data.feed_weight={mode!r} is not supported by {type(model).__name__}")
        if mode == "size_power":
            if "feed_size" not in features:
                raise ValueError("data.feed_weight='size_power' needs the feed_size feature (context=True)")
            fit_kwargs["weight"] = size_power_weights(
                X[:, features.index("feed_size")], float(cfg.data.get("feed_weight_alpha", 0.5))
            )
        elif mode == "single_pos":
            pos = train_table.frame.group_by("feed_id").agg(pl.col("target").sum().alias("_pos"))
            positives = train_table.frame.select("feed_id").join(pos, on="feed_id", how="left", maintain_order="left")
            fit_kwargs["weight"] = single_pos_weights(
                positives["_pos"].to_numpy(), float(cfg.data.get("pos_weight_alpha", 1.0))
            )
        elif mode == "error_aware":
            fit_kwargs["weight"] = _oof_train_weights(cfg, X, y, train_table.frame["feed_id"].to_numpy(), seed)
        elif mode == "inversion_proxy":
            fit_kwargs["weight"] = inversion_proxy_weights(
                train_table.frame["pos"].to_numpy(), y, float(cfg.data.get("inversion_alpha", 1.0))
            )
        else:
            fit_kwargs["weight"] = feed_weights(groups, mode)
    del train_table
    val_table = load_table("val", cfg.data)
    if features != val_table.features:
        raise ValueError(f"Feature mismatch train/val: {set(features) ^ set(val_table.features)}")
    logger.info(f"train {train_shape}, val {val_table.frame.shape}, {len(features)} features, "
                f"X {X.nbytes / 1e9:.1f} GB, loaded in {time.time() - started:.0f}s")
    val_frame = val_table.frame
    runner = Runner(cfg, out, val_table.X, val_table.y, val_table.feed, [HOOKS.build(h) for h in cfg.hooks],
                    predict_wrap=lambda fn: pos_averaged(fn, features, cfg.data))
    for hook in runner.hooks:
        hook.before_run(runner)

    fit_started = time.time()
    model.fit(X, y, groups, features, runner, **fit_kwargs)
    del X
    fit_seconds = time.time() - fit_started

    finish(cfg, out, runner, val_frame, train_info, len(features), fit_seconds, model.save,
           model.feature_importance() if hasattr(model, "feature_importance") else None)
    logger.remove(sink)
    return runner.results


def finish(cfg: Config, out: Path, runner: Runner, val_frame: pl.DataFrame, train_info: dict, n_features: int,
           fit_seconds: float, save_model, importance: dict | None) -> dict:
    """Shared tail of a run: metrics of runner.best_pred on val, slices, paired bootstrap
    vs the baseline, artifacts, README/HYPOTHESES.md, after_run hooks."""
    exp = cfg.experiment
    pred = runner.best_pred
    feeds, per_feed = ndcg_per_feed(runner.val_feed, pred, runner.val_y)
    slices = _slices(val_frame, per_feed, feeds, pred)
    results = {
        "experiment": exp.id, "hypothesis": exp.get("hypothesis"), "started": runner.started_at,
        "finished": datetime.now().isoformat(timespec="seconds"),
        "git": runner.git, "feature_version": cfg.data.feature_version, "train": train_info,
        "best_step": runner.best["step"], "val": runner.best["metrics"], "slices": slices,
        "train_time_sec": round(fit_seconds), "n_features": n_features,
    }
    pred_frame = val_frame.select("feed_id", "item_id").with_columns(pl.Series("score", pred))
    pred_frame.write_parquet(out / "val_pred.parquet")

    baseline = exp.get("baseline")
    if baseline:
        base_path = run_dir(baseline) / "val_pred.parquet"
        if base_path.exists():
            joined = val_frame.select("feed_id", "item_id", "target").join(
                pl.read_parquet(base_path).rename({"score": "base"}), on=["feed_id", "item_id"]
            ).join(pred_frame, on=["feed_id", "item_id"])
            results["vs_baseline"] = {"baseline": baseline, **paired_bootstrap(
                joined["feed_id"].to_numpy(), joined["base"].to_numpy(), joined["score"].to_numpy(), joined["target"].to_numpy())}
            results["vs_baseline_ndcg30"] = {"baseline": baseline, **paired_bootstrap(
                joined["feed_id"].to_numpy(), joined["base"].to_numpy(), joined["score"].to_numpy(),
                joined["target"].to_numpy(), top=30)}
        else:
            logger.warning(f"baseline {baseline}: no val_pred.parquet in {base_path.parent}")

    save_model(out / "model")
    if importance is not None:
        (out / "feature_importance.json").write_text(json.dumps(importance, indent=1))
    readme = Path(cfg._path).parent / "README.md" if cfg.get("update_readme", True) else None
    _save_results(out, results, readme)
    for hook in runner.hooks:  # hooks may add info (e.g. results["mlflow"])
        hook.after_run(runner, results)
    _save_results(out, results, readme)
    logger.info(f"RESULT {exp.id}: {results['val']} best_step={results['best_step']}")
    runner.results = results
    return results
