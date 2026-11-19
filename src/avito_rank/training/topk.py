"""Top-k membership probability with class weighting and a tuned threshold (H-046).

For each k, the target is `target=1 and base-rank <= k`. A binary LightGBM is trained
with `scale_pos_weight=neg/pos`, calibrated on an inner 20% split, and its OOF
probabilities are reported in equal-frequency 5% bins. The threshold is selected on
OOF to maximise F1; this is a diagnostic model, not a reranker.
"""
import json
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import polars as pl
from loguru import logger

from ..core.config import Config
from ..core.frontmatter import set_frontmatter
from ..core.paths import REPO_ROOT, run_dir
from ..features.tabular import load_table
from ..tracking.hypotheses import update as update_hypotheses
from ..uncertainty import apply_calibration, brier_score, expected_calibration_error, isotonic_calibration, rank_positions
from .cv import user_folds
from .runner import git_state, prepare_run

START, END = "<!-- results:start -->", "<!-- results:end -->"


def _model(X, y, features, cfg, seed):
    positive = max(int(y.sum()), 1)
    params = {"objective": "binary", "metric": "None", "learning_rate": 0.05, "num_leaves": 31,
              "min_data_in_leaf": 100, "feature_fraction": 0.8, "bagging_fraction": 0.8, "bagging_freq": 1,
              "lambda_l2": 10.0, "num_threads": cfg.model.params.get("num_threads", 14), "verbose": -1,
              "seed": seed, "scale_pos_weight": float((len(y) - positive) / positive)}
    return lgb.train(params, lgb.Dataset(X, y, feature_name=features, free_raw_data=True),
                     num_boost_round=int(cfg.topk.get("num_boost_round", 200)))


def _threshold(p, y):
    grid = np.quantile(p, np.linspace(0.5, 0.999, 200))
    best = (0.5, -1.0, 0.0, 0.0)
    for t in np.unique(grid):
        pred = p >= t
        tp = int((pred & (y == 1)).sum())
        fp = int((pred & (y == 0)).sum())
        fn = int((~pred & (y == 1)).sum())
        precision = tp / max(tp + fp, 1)
        recall = tp / max(tp + fn, 1)
        f1 = 2 * precision * recall / max(precision + recall, 1e-9)
        if f1 > best[1]:
            best = (float(t), f1, precision, recall)
    return best


def _bins(p, y, width):
    edges = np.quantile(p, np.linspace(0, 1, int(round(1 / width)) + 1))
    edges = np.maximum.accumulate(edges + np.arange(len(edges)) * 1e-12)
    b = np.clip(np.searchsorted(edges[1:], p, side="left"), 0, int(round(1 / width)) - 1)
    frame = pl.DataFrame({"bin": b, "p": p, "y": y})
    g = frame.group_by("bin").agg(pl.len().alias("n"), pl.col("y").sum().alias("positives"),
                                  pl.col("y").mean().alias("rate"), pl.col("p").mean().alias("mean_p"))
    full = pl.DataFrame({"bin": np.arange(int(round(1 / width)))})
    return full.join(g, on="bin", how="left").with_columns(
        pl.col("n", "positives").fill_null(0), pl.col("rate", "mean_p").fill_null(0.0),
        pl.col("bin").map_elements(lambda i: f"{i * width:.0%}-{(i + 1) * width:.0%}", return_dtype=pl.String).alias("bin_label")
    ).sort("bin")


def train_topk(cfg: Config) -> dict:
    out, sink, seed = prepare_run(cfg)
    started = time.time()
    tcfg = cfg.topk
    base_run = tcfg["base_run"]
    ks = [int(k) for k in tcfg.get("k", [10, 30])]
    base = pl.read_parquet(run_dir(base_run) / "val_pred.parquet").select("feed_id", "item_id", pl.col("score").alias("base"))
    val = load_table("val", cfg.data)
    frame = val.frame.select("feed_id", "item_id", "user_id", "target").join(
        base, on=["feed_id", "item_id"], how="left", maintain_order="left"
    )
    if frame["base"].null_count():
        raise ValueError(f"{base_run}: missing val scores")
    feed, users = frame["feed_id"].to_numpy(), frame["user_id"].to_numpy()
    target = frame["target"].to_numpy().astype(np.float32)
    score = frame["base"].to_numpy().astype(np.float32)
    rank = rank_positions(score, feed)
    X = np.column_stack([val.X, score, rank]).astype(np.float32, copy=False)
    features = [*val.features, "base_score", "rank"]
    fold = user_folds(users, int(tcfg.get("folds", 5)), int(tcfg.get("seed", 0)))
    result = {}
    all_bins = []
    for k in ks:
        y = ((target == 1) & (rank <= k)).astype(np.float32)
        p = np.empty(len(frame), np.float32)
        for f in range(int(fold.max()) + 1):
            fit, held = fold != f, fold == f
            inner = user_folds(users[fit], 5, int(tcfg.get("seed", 0)) + 100)
            train = np.zeros(len(frame), bool); calib = np.zeros(len(frame), bool)
            train[fit] = inner != 0; calib[fit] = inner == 0
            m = _model(X[train], y[train], features, cfg, seed + f)
            xs, ys = isotonic_calibration(m.predict(X[calib]), y[calib])
            p[held] = apply_calibration(m.predict(X[held]), xs, ys)
        threshold, f1, precision, recall = _threshold(p, y)
        bins = _bins(p, y, float(tcfg.get("bin_width", 0.05))).with_columns(pl.lit(k).alias("k"))
        all_bins.append(bins)
        result[str(k)] = {
            "prevalence": float(y.mean()), "brier": brier_score(y, p), "ece": expected_calibration_error(y, p),
            "threshold": threshold, "precision": precision, "recall": recall, "f1": f1,
            "predicted_positive_rate": float((p >= threshold).mean()),
        }
        logger.info(f"topk{k}: prevalence={y.mean():.4%}, threshold={threshold:.4f}, F1={f1:.4f}, "
                    f"precision={precision:.4f}, recall={recall:.4f}")
    bins = pl.concat(all_bins, how="diagonal_relaxed")
    bins.write_csv(out / "topk_bins.csv")
    (out / "topk.json").write_text(json.dumps(result, indent=2) + "\n")
    results = {
        "experiment": cfg.experiment.id, "hypothesis": cfg.experiment.get("hypothesis"),
        "finished": time.strftime("%Y-%m-%dT%H:%M:%S"), "git": git_state(),
        "feature_version": cfg.data.feature_version,
        "train": {"rows": len(frame), "feeds": len(np.unique(feed)), "folds": int(tcfg.get("folds", 5)),
                  "base_run": base_run},
        "best_step": int(tcfg.get("num_boost_round", 200)), "val": {"ndcg": float("nan")},
        "n_features": len(features), "train_time_sec": round(time.time() - started), "topk": result,
    }
    (out / "results.json").write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n")
    _write_readme(cfg, result, bins)
    update_hypotheses(REPO_ROOT)
    logger.remove(sink)
    return results


def _write_readme(cfg: Config, result: dict, bins: pl.DataFrame) -> None:
    path = Path(cfg._path).parent / "README.md"
    if not path.exists():
        return
    text = set_frontmatter(path.read_text(), {"status": "done", "val_ndcg": None, "delta": None, "delta_ci95": None})
    lines = ["_Top-k probability: class-weighted binary model; NDCG не меняется._", "",
             "| k | prevalence | Brier | ECE | threshold | precision | recall | F1 |",
             "|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for k, r in result.items():
        lines.append(f"| {k} | {r['prevalence']:.3%} | {r['brier']:.4f} | {r['ece']:.4f} | "
                     f"{r['threshold']:.4f} | {r['precision']:.3f} | {r['recall']:.3f} | {r['f1']:.3f} |")
    body = "\n".join(lines) + "\n\nПолные 5% bins: `$AVITO_WORK_DIR/runs/<id>/topk_bins.csv`."
    if START in text and END in text:
        head, rest = text.split(START, 1)
        _, tail = rest.split(END, 1)
        text = f"{head}{START}\n{body}\n{END}{tail}"
    path.write_text(text)
