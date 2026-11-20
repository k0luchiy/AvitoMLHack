"""Wild-guess suppression on top of base scores (H-049).

Train an OOF P(position error) confidence, then test confidence-aware score shrinkage
and fallback to stage2 only for top-k candidates. Parameters are selected on the other
folds and applied to the held fold. This never randomises candidates: offline ranking
has no feedback, so random exploration only adds variance.
"""
import json
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import polars as pl
from loguru import logger

from ..core.config import Config
from ..core.paths import REPO_ROOT, run_dir
from ..features.tabular import load_table
from ..metrics import ndcg, ndcg_report, paired_bootstrap
from ..tracking.hypotheses import update as update_hypotheses
from ..uncertainty import apply_calibration, isotonic_calibration, rank_percentiles
from .cv import user_folds
from .runner import git_state, prepare_run

START, END = "<!-- results:start -->", "<!-- results:end -->"


def _z(values, feed):
    return pl.DataFrame({"feed_id": feed, "v": values}).with_columns(
        pl.when(pl.col("v").std(ddof=0).over("feed_id") > 0)
        .then((pl.col("v") - pl.col("v").mean().over("feed_id")) / pl.col("v").std(ddof=0).over("feed_id"))
        .otherwise(0.0).alias("z")
    )["z"].to_numpy()


def _slices(feed):
    order = np.argsort(feed, kind="stable")
    f = feed[order]
    starts = np.r_[0, np.flatnonzero(f[1:] != f[:-1]) + 1]
    ends = np.r_[starts[1:], len(f)]
    return [order[s:e] for s, e in zip(starts, ends)]


def _top(score, idx, k):
    return idx[np.argsort(-score[idx], kind="stable")[:k]]


def _fit_confidence(X, residual, features, fold, users, cfg, seed):
    y = (np.abs(residual) > float(cfg.wild_guess.get("error_threshold", 0.5))).astype(np.float32)
    conf = np.empty(len(y), np.float32)
    for f in range(int(fold.max()) + 1):
        fit, held = fold != f, fold == f
        inner = user_folds(users[fit], 5, seed + 100 + f)
        train = np.zeros(len(y), bool); calib = np.zeros(len(y), bool)
        train[fit] = inner != 0; calib[fit] = inner == 0
        params = {"objective": "binary", "metric": "None", "learning_rate": 0.05, "num_leaves": 31,
                  "min_data_in_leaf": 200, "feature_fraction": 0.8, "bagging_fraction": 0.8,
                  "bagging_freq": 1, "lambda_l2": 10.0, "num_threads": cfg.model.params.get("num_threads", 14),
                  "verbose": -1, "seed": seed + f}
        model = lgb.train(params, lgb.Dataset(X[train], y[train], feature_name=features, free_raw_data=True),
                          num_boost_round=int(cfg.wild_guess.get("num_boost_round", 120)))
        xs, ys = isotonic_calibration(model.predict(X[calib]), y[calib])
        p = apply_calibration(model.predict(X[held]), xs, ys)
        conf[held] = 1.0 - p
    return conf


def _shrink_topk(base, conf, feed, fold, target, topk, lambdas):
    base_z = _z(base, feed)
    out = base_z.copy(); chosen = []
    for f in range(int(fold.max()) + 1):
        fit, held = fold != f, fold == f
        best_l, best_v = 0.0, -np.inf
        for lam in lambdas:
            candidate = base_z.copy()
            for idx in _slices(feed):
                top = _top(base, idx, topk)
                candidate[top] = base_z[top] * (1.0 - lam * (1.0 - conf[top]))
            v = ndcg(feed[fit], candidate[fit], target[fit])
            if v > best_v:
                best_l, best_v = float(lam), v
        candidate = base_z.copy()
        for idx in _slices(feed):
            top = _top(base, idx, topk)
            candidate[top] = base_z[top] * (1.0 - best_l * (1.0 - conf[top]))
        out[held] = candidate[held]
        chosen.append({"fold": f, "lambda": best_l, "fit_ndcg": best_v})
    return out, chosen


def _fallback_topk(base, stage, conf, feed, fold, target, topk, thresholds):
    base_z, stage_z = _z(base, feed), _z(stage, feed)
    out = base_z.copy(); chosen = []
    for f in range(int(fold.max()) + 1):
        fit, held = fold != f, fold == f
        best_t, best_v = 1.1, -np.inf
        for t in thresholds:
            candidate = base_z.copy()
            for idx in _slices(feed):
                top = _top(base, idx, topk)
                low = top[conf[top] < t]
                candidate[low] = stage_z[low]
            v = ndcg(feed[fit], candidate[fit], target[fit])
            if v > best_v:
                best_t, best_v = float(t), v
        candidate = base_z.copy()
        for idx in _slices(feed):
            top = _top(base, idx, topk)
            low = top[conf[top] < best_t]
            candidate[low] = stage_z[low]
        out[held] = candidate[held]
        chosen.append({"fold": f, "threshold": best_t, "fit_ndcg": best_v})
    return out, chosen


def train_wild_guess(cfg: Config) -> dict:
    out, sink, seed = prepare_run(cfg)
    started = time.time()
    w = cfg.wild_guess
    base_run, stage_run = w["base_run"], w["stage2_run"]
    base = pl.read_parquet(run_dir(base_run) / "val_pred.parquet").select("feed_id", "item_id", pl.col("score").alias("base"))
    stage = pl.read_parquet(run_dir(stage_run) / "val_pred.parquet").select("feed_id", "item_id", pl.col("score").alias("stage"))
    val = load_table("val", cfg.data)
    frame = val.frame.select("feed_id", "item_id", "user_id", "target").join(
        base, on=["feed_id", "item_id"], how="left", maintain_order="left"
    ).join(stage, on=["feed_id", "item_id"], how="left")
    if frame["base"].null_count() or frame["stage"].null_count():
        raise ValueError("base/stage predictions do not cover val")
    feed, users = frame["feed_id"].to_numpy(), frame["user_id"].to_numpy()
    target = frame["target"].to_numpy().astype(np.float32)
    base_s, stage_s = frame["base"].to_numpy().astype(np.float32), frame["stage"].to_numpy().astype(np.float32)
    percentile = rank_percentiles(base_s, feed)
    residual = target - percentile
    X = np.column_stack([val.X, base_s, percentile]).astype(np.float32, copy=False)
    features = [*val.features, "base_score", "rank_percentile"]
    fold = user_folds(users, int(w.get("folds", 5)), int(w.get("seed", 0)))
    conf = _fit_confidence(X, residual, features, fold, users, cfg, seed)
    pl.DataFrame({"feed_id": feed, "item_id": frame["item_id"].to_numpy(), "confidence": conf}).write_parquet(out / "confidence_pred.parquet")
    modes = {
        "shrink_top10": _shrink_topk(base_s, conf, feed, fold, target, 10, [float(x) for x in w.get("lambda_grid", [0, .1, .2, .4, .6, .8, 1])]),
        "shrink_top30": _shrink_topk(base_s, conf, feed, fold, target, 30, [float(x) for x in w.get("lambda_grid", [0, .1, .2, .4, .6, .8, 1])]),
        "fallback_top10": _fallback_topk(base_s, stage_s, conf, feed, fold, target, 10, [float(x) for x in w.get("threshold_grid", [0, .2, .4, .6, .8])]),
        "fallback_top30": _fallback_topk(base_s, stage_s, conf, feed, fold, target, 30, [float(x) for x in w.get("threshold_grid", [0, .2, .4, .6, .8])]),
    }
    summary = {"base": ndcg_report(feed, base_s, target), "stage2": ndcg_report(feed, stage_s, target), "modes": {}}
    for name, (score, choice) in modes.items():
        m = ndcg_report(feed, score, target)
        d = paired_bootstrap(feed, base_s, score, target, seed=seed)
        summary["modes"][name] = {"val": m, "vs_base": d,
                                  "vs_stage2": paired_bootstrap(feed, stage_s, score, target, seed=seed),
                                  "choice": choice}
    (out / "wild_guess.json").write_text(json.dumps(summary, indent=2) + "\n")
    results = {
        "experiment": cfg.experiment.id, "hypothesis": cfg.experiment.get("hypothesis"),
        "finished": time.strftime("%Y-%m-%dT%H:%M:%S"), "git": git_state(), "feature_version": cfg.data.feature_version,
        "train": {"rows": len(frame), "feeds": len(np.unique(feed)), "folds": int(w.get("folds", 5)),
                  "base_run": base_run, "stage2_run": stage_run},
        "best_step": int(w.get("num_boost_round", 120)), "val": ndcg_report(feed, base_s, target),
        "n_features": len(features), "train_time_sec": round(time.time() - started), "wild_guess": summary,
    }
    (out / "results.json").write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n")
    _write_readme(cfg, results, summary)
    update_hypotheses(REPO_ROOT)
    logger.remove(sink)
    logger.info(f"RESULT {cfg.experiment.id}: base={summary['base']['ndcg']:.5f}, stage2={summary['stage2']['ndcg']:.5f}, "
                f"best={max(x['val']['ndcg'] for x in summary['modes'].values()):.5f}")
    return results


def _write_readme(cfg: Config, results: dict, summary: dict) -> None:
    path = Path(cfg._path).parent / "README.md"
    if not path.exists():
        return
    from ..core.frontmatter import set_frontmatter
    text = set_frontmatter(path.read_text(), {"status": "done", "val_ndcg": results["val"]["ndcg"], "delta": None,
                                               "delta_ci95": None})
    lines = [f"_Обновлено автоматически: {results['finished']} _", "",
             f"Base: **{summary['base']['ndcg']:.5f}**; stage2: **{summary['stage2']['ndcg']:.5f}**.", "",
             "| mode | NDCG | Δ к base | 95% CI |", "|---|---:|---:|---|"]
    for name, r in summary["modes"].items():
        d = r["vs_base"]
        lines.append(f"| {name} | **{r['val']['ndcg']:.5f}** | {d['delta']:+.5f} | "
                     f"[{d['ci95'][0]:+.5f}, {d['ci95'][1]:+.5f}] |")
    body = "\n".join(lines)
    if START in text and END in text:
        head, rest = text.split(START, 1)
        _, tail = rest.split(END, 1)
        text = f"{head}{START}\n{body}\n{END}{tail}"
    path.write_text(text)
