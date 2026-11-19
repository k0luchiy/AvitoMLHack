"""Expected NDCG-loss risk model and risk-aware rerank (H-040).

Two-part candidate model:
  p_loss(x)  = P(NDCG-loss_i > 0)
  severity   = E[loss_i | loss_i > 0]
  risk       = p_loss * severity

`loss_i` is the exact positive-candidate NDCG-loss attribution from
`avito_rank.uncertainty.ndcg_loss_attribution`; it sums to 1 - NDCG per feed.
Outer user folds + inner calibration split keep calibration/evaluation disjoint.
The rerank uses OOF risk and cross-fits lambda: for each fold lambda is chosen on
the other folds and applied to the held fold.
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
from ..metrics import ndcg, ndcg_report, paired_bootstrap
from ..tracking.hypotheses import update as update_hypotheses
from ..uncertainty import (
    apply_calibration,
    brier_score,
    expected_calibration_error,
    isotonic_calibration,
    ndcg_loss_attribution,
    rank_percentiles,
    spearman_correlation,
)
from .cv import user_folds
from .runner import git_state, prepare_run

START, END = "<!-- results:start -->", "<!-- results:end -->"


def _params(cfg: Config, objective: str, seed: int) -> dict:
    return {
        "objective": objective, "metric": "None", "learning_rate": 0.05,
        "num_leaves": 31, "min_data_in_leaf": 200, "feature_fraction": 0.8,
        "bagging_fraction": 0.8, "bagging_freq": 1, "lambda_l2": 10.0,
        "num_threads": cfg.model.params.get("num_threads", 14), "verbose": -1, "seed": seed,
    }


def _train(X, y, features, cfg, objective, seed):
    return lgb.train(_params(cfg, objective, seed), lgb.Dataset(X, y, feature_name=features, free_raw_data=True),
                     num_boost_round=int(cfg.risk.get("num_boost_round", 150)))


def _zscore(values: np.ndarray, feed: np.ndarray) -> np.ndarray:
    frame = pl.DataFrame({"feed_id": np.asarray(feed), "v": np.asarray(values, np.float64)})
    return frame.with_columns(
        pl.when(pl.col("v").std(ddof=0).over("feed_id") > 0)
        .then((pl.col("v") - pl.col("v").mean().over("feed_id")) / pl.col("v").std(ddof=0).over("feed_id"))
        .otherwise(0.0).cast(pl.Float64).alias("z")
    )["z"].to_numpy()


def _bins(risk: np.ndarray, loss: np.ndarray, width: float) -> pl.DataFrame:
    # Equal-frequency risk bins: 5% of candidates each, so every bin is comparable.
    edges = np.quantile(risk, np.linspace(0, 1, int(round(1 / width)) + 1))
    edges = np.maximum.accumulate(edges + np.arange(len(edges)) * 1e-12)
    bin = np.clip(np.searchsorted(edges[1:], risk, side="left"), 0, int(round(1 / width)) - 1)
    frame = pl.DataFrame({"risk": risk, "loss": loss, "error": (loss > 0).astype(np.int8), "bin": bin})
    grouped = frame.group_by("bin").agg(
        n=pl.len(), errors=pl.col("error").sum(), error_rate=pl.col("error").mean(),
        loss_sum=pl.col("loss").sum(), mean_loss=pl.col("loss").mean(),
        mean_risk=pl.col("risk").mean(),
    )
    full = pl.DataFrame({"bin": np.arange(int(round(1 / width)))})
    out = full.join(grouped, on="bin", how="left").with_columns(
        pl.col("n", "errors").fill_null(0),
        pl.col("error_rate", "loss_sum", "mean_loss", "mean_risk").fill_null(0.0),
        pl.col("bin").map_elements(lambda i: f"{i * width:.0%}-{(i + 1) * width:.0%}", return_dtype=pl.String).alias("bin_label"),
    ).sort("bin")
    total = float(out["loss_sum"].sum()) or 1.0
    return out.with_columns((pl.col("loss_sum") / total).alias("loss_share")).select(
        "bin", "bin_label", "n", "errors", "error_rate", "loss_sum", "loss_share", "mean_loss", "mean_risk"
    )


def train_risk(cfg: Config) -> dict:
    out, sink, seed = prepare_run(cfg)
    started = time.time()
    rcfg = cfg.risk
    base_run = rcfg["base_run"]
    folds = int(rcfg.get("folds", 5))
    width = float(rcfg.get("bin_width", 0.05))
    base = pl.read_parquet(run_dir(base_run) / "val_pred.parquet").select(
        "feed_id", "item_id", pl.col("score").alias("base_score")
    )
    val = load_table("val", cfg.data)
    frame = val.frame.select("feed_id", "item_id", "user_id", "target").join(
        base, on=["feed_id", "item_id"], how="left", maintain_order="left"
    )
    if frame["base_score"].null_count():
        raise ValueError(f"{base_run}: {frame['base_score'].null_count()} val rows have no score")
    feed = frame["feed_id"].to_numpy()
    users = frame["user_id"].to_numpy()
    target = frame["target"].to_numpy().astype(np.float32)
    scores = frame["base_score"].to_numpy().astype(np.float32)
    loss = ndcg_loss_attribution(target, scores, feed)
    percentile = rank_percentiles(scores, feed)
    X = np.column_stack([val.X, scores, percentile]).astype(np.float32, copy=False)
    features = [*val.features, "base_score", "rank_percentile"]
    fold = user_folds(users, folds, int(rcfg.get("seed", 0)))

    p_loss = np.empty(len(frame), np.float32)
    severity = np.empty(len(frame), np.float32)
    fit_started = time.time()
    for k in range(folds):
        fit, held = fold != k, fold == k
        inner = user_folds(users[fit], 5, int(rcfg.get("seed", 0)) + 100)
        train = np.zeros(len(frame), bool); calib = np.zeros(len(frame), bool)
        train[fit] = inner != 0; calib[fit] = inner == 0
        label = (loss > 0).astype(np.float32)
        p_model = _train(X[train], label[train], features, cfg, "binary", seed + k)
        xs, ys = isotonic_calibration(p_model.predict(X[calib]), label[calib], int(rcfg.get("calibration_bins", 20)))
        p_loss[held] = apply_calibration(p_model.predict(X[held]), xs, ys)
        positive = loss > 0
        positive_train = train & positive
        positive_held = held & positive
        s_model = _train(X[positive_train], loss[positive_train], features, cfg, "regression", seed + k + 1000)
        severity[held] = np.clip(s_model.predict(X[held]), 0.0, 1.0)
        logger.info(f"risk fold {k + 1}/{folds}: {time.time() - fit_started:.0f}s")

    risk = np.clip(p_loss * severity, 0.0, 1.0)
    base_metrics = ndcg_report(feed, scores, target)
    loss_total = float(loss.sum())
    bins = _bins(risk, loss, width)
    bins.write_csv(out / "risk_bins.csv")
    # OOF risk for downstream stacking (H-027). This is not a ranking score: the
    # experiment's val_ndcg stays the base model's NDCG.
    risk_pred = frame.select("feed_id", "item_id").with_columns(pl.Series("score", risk))
    risk_pred.write_parquet(out / "risk_pred.parquet")
    risk_pred.write_parquet(out / "val_pred.parquet")

    # Cross-fitted risk penalty: choose lambda on the other folds, apply to the held fold.
    base_z, risk_z = _zscore(scores, feed), _zscore(risk, feed)
    grid = [float(v) for v in rcfg.get("lambda_grid", [0.0, 0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0])]
    adjusted = base_z.copy()
    chosen = []
    for k in range(folds):
        fit, held = fold != k, fold == k
        best_lambda, best_ndcg = 0.0, -np.inf
        for lam in grid:
            candidate = base_z.copy() - lam * risk_z
            value = ndcg(feed[fit], candidate[fit], target[fit])
            if value > best_ndcg:
                best_lambda, best_ndcg = lam, value
        adjusted[held] = base_z[held] - best_lambda * risk_z[held]
        chosen.append({"fold": k, "lambda": best_lambda, "fit_ndcg": best_ndcg})
    rerank_metrics = ndcg_report(feed, adjusted, target)
    rerank_delta = paired_bootstrap(feed, scores, adjusted, target, seed=int(rcfg.get("seed", 0)))
    (out / "risk_rerank.json").write_text(json.dumps({"chosen": chosen, "metrics": rerank_metrics, "vs_base": rerank_delta}, indent=2) + "\n")

    overall = {
        "base_run": base_run, "folds": folds, "base_val_ndcg": float(base_metrics["ndcg"]),
        "loss_total": loss_total, "p_loss_brier": brier_score((loss > 0).astype(np.float32), p_loss),
        "p_loss_ece": expected_calibration_error((loss > 0).astype(np.float32), p_loss),
        "risk_loss_spearman": spearman_correlation(risk, loss),
        "risk_mean": float(risk.mean()), "top5_loss_share": float(bins.tail(1)["loss_share"].sum()),
        "rerank_ndcg": float(rerank_metrics["ndcg"]), "rerank_delta": float(rerank_delta["delta"]),
        "rerank_ci95": rerank_delta["ci95"], "chosen_lambda": [c["lambda"] for c in chosen],
    }
    (out / "risk.json").write_text(json.dumps(overall, indent=2) + "\n")
    results = {
        "experiment": cfg.experiment.id, "hypothesis": cfg.experiment.get("hypothesis"),
        "finished": time.strftime("%Y-%m-%dT%H:%M:%S"), "git": git_state(),
        "feature_version": cfg.data.feature_version,
        "train": {"rows": len(frame), "feeds": len(np.unique(feed)), "folds": folds, "base_run": base_run},
        "best_step": int(rcfg.get("num_boost_round", 150)), "val": base_metrics,
        "n_features": len(features), "train_time_sec": round(time.time() - fit_started),
        "risk": overall,
    }
    (out / "results.json").write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n")
    _write_readme(cfg, results, overall, bins)
    update_hypotheses(REPO_ROOT)
    logger.remove(sink)
    logger.info(f"RESULT {cfg.experiment.id}: base={base_metrics['ndcg']:.5f}, rerank={rerank_metrics['ndcg']:.5f}, "
                f"delta={rerank_delta['delta']:+.5f}")
    return results


def _write_readme(cfg: Config, results: dict, overall: dict, bins: pl.DataFrame) -> None:
    path = Path(cfg._path).parent / "README.md"
    if not path.exists():
        return
    text = set_frontmatter(path.read_text(), {
        "status": "done", "val_ndcg": results["val"]["ndcg"], "delta": None, "delta_ci95": None,
    })
    lines = [
        f"_Обновлено автоматически: {results['finished']}, commit `{results['git']['commit'][:7]}`_",
        "", f"Base val NDCG: **{overall['base_val_ndcg']:.5f}**; base: `{overall['base_run']}`.",
        "", "| Метрика | Значение |", "|---|---:|",
        f"| p_loss Brier | {overall['p_loss_brier']:.4f} |",
        f"| p_loss ECE | {overall['p_loss_ece']:.4f} |",
        f"| Spearman(risk, loss) | {overall['risk_loss_spearman']:+.4f} |",
        f"| top-5% risk: доля всего loss | {overall['top5_loss_share']:.2%} |",
        f"| rerank NDCG | **{overall['rerank_ndcg']:.5f}** |",
        f"| rerank Δ к base | {overall['rerank_delta']:+.5f} [{overall['rerank_ci95'][0]:+.5f}, {overall['rerank_ci95'][1]:+.5f}] |",
        f"| λ по фолдам | {overall['chosen_lambda']} |",
        "", "### 5% risk bins", "",
        "| bin | n | errors | error rate | loss sum | loss share | mean loss | mean risk |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in bins.iter_rows(named=True):
        lines.append(
            f"| {r['bin_label']} | {int(r['n']):,} | {int(r['errors']):,} | {r['error_rate']:.2%} | "
            f"{r['loss_sum']:.2f} | {r['loss_share']:.2%} | {r['mean_loss']:.4f} | {r['mean_risk']:.4f} |"
        )
    body = "\n".join(lines)
    if START in text and END in text:
        head, rest = text.split(START, 1)
        _, tail = rest.split(END, 1)
        text = f"{head}{START}\n{body}\n{END}{tail}"
    path.write_text(text)
