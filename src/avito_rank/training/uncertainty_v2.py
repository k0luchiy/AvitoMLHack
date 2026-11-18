"""Uncertainty v2: calibrated error/top-k probabilities and conformal absolute error.

Modes (config `uncertainty_v2.modes`):
  error     P(|rank residual| > error_threshold), calibrated
  topk10    P(true positive in base top-10), calibrated
  topk30    P(true positive in base top-30), calibrated
  abs_error 90% conformal upper bound on |residual|; confidence = 1 - upper
  feed      P(feed NDCG-loss > 0.5), calibrated
  ensemble  disagreement of the blend members (no training)

All candidate models use 5 outer user folds and an inner 20% calibration split, so
calibration and evaluation rows are disjoint. Base scores are out-of-sample w.r.t. train.
The base ranking is not changed.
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
from ..metrics import ndcg_per_feed, ndcg_report
from ..tracking.hypotheses import update as update_hypotheses
from ..uncertainty import (
    apply_calibration,
    bin_label,
    brier_score,
    confidence_bins,
    expected_calibration_error,
    feed_ndcg_loss,
    isotonic_calibration,
    ndcg_loss_attribution,
    rank_percentiles,
    rank_positions,
    spearman_correlation,
)
from .cv import user_folds
from .runner import git_state, prepare_run

START, END = "<!-- results:start -->", "<!-- results:end -->"


def _binary_model(X, y, features, cfg: Config, seed: int):
    params = {
        "objective": "binary", "metric": "auc", "learning_rate": 0.05,
        "num_leaves": 31, "min_data_in_leaf": 200, "feature_fraction": 0.8,
        "bagging_fraction": 0.8, "bagging_freq": 1, "lambda_l2": 10.0,
        "num_threads": cfg.model.params.get("num_threads", 14), "verbose": -1, "seed": seed,
    }
    return lgb.train(params, lgb.Dataset(X, y, feature_name=features, free_raw_data=True),
                     num_boost_round=int(cfg.uncertainty_v2.get("num_boost_round", 120)))


def _quantile_model(X, y, features, quantile, cfg: Config, seed: int):
    params = {
        "objective": "quantile", "alpha": quantile, "metric": "quantile",
        "learning_rate": 0.05, "num_leaves": 31, "min_data_in_leaf": 200,
        "feature_fraction": 0.8, "bagging_fraction": 0.8, "bagging_freq": 1,
        "lambda_l2": 10.0, "num_threads": cfg.model.params.get("num_threads", 14),
        "verbose": -1, "seed": seed,
    }
    return lgb.train(params, lgb.Dataset(X, y, feature_name=features, free_raw_data=True),
                     num_boost_round=int(cfg.uncertainty_v2.get("num_boost_round", 120)))


def _fit_binary(X, y, features, fit, calib, held, cfg, seed):
    model = _binary_model(X[fit], y[fit], features, cfg, seed)
    xs, ys = isotonic_calibration(model.predict(X[calib]), y[calib], int(cfg.uncertainty_v2.get("calibration_bins", 20)))
    return apply_calibration(model.predict(X[held]), xs, ys)


def _fit_abs(X, residual, features, fit, calib, held, cfg, seed):
    target = np.abs(residual)
    model = _quantile_model(X[fit], target[fit], features, float(cfg.uncertainty_v2.get("quantile", 0.9)), cfg, seed)
    q_cal = np.clip(model.predict(X[calib]), 0.0, 1.0)
    q_held = np.clip(model.predict(X[held]), 0.0, 1.0)
    nonconformity = target[calib] - q_cal
    correction = float(np.quantile(nonconformity, float(cfg.uncertainty_v2.get("quantile", 0.9)), method="higher"))
    return np.clip(q_held + correction, 0.0, 1.0)


def _candidate_bins(mode: str, confidence: np.ndarray, error: np.ndarray, loss: np.ndarray,
                    covered: np.ndarray | None, width: float) -> pl.DataFrame:
    frame = pl.DataFrame({
        "confidence": confidence, "error": error.astype(np.int8), "loss": loss,
        "covered": covered if covered is not None else np.zeros(len(confidence), bool),
    }).with_columns(pl.Series("bin", confidence_bins(confidence, width)))
    grouped = frame.group_by("bin").agg(
        n=pl.len(), errors=pl.col("error").sum(), error_rate=pl.col("error").mean(),
        loss_sum=pl.col("loss").sum(), mean_loss=pl.col("loss").mean(),
        mean_confidence=pl.col("confidence").mean(), coverage=pl.col("covered").mean(),
    )
    full = pl.DataFrame({"bin": np.arange(int(round(1 / width)))})
    out = full.join(grouped, on="bin", how="left").with_columns(
        pl.col("n", "errors").fill_null(0),
        pl.col("error_rate", "loss_sum", "mean_loss", "mean_confidence", "coverage").fill_null(0.0),
        pl.col("bin").map_elements(lambda i: bin_label(int(i), width), return_dtype=pl.String).alias("bin_label"),
    )
    return out.with_columns(pl.lit(mode).alias("mode")).select(
        "mode", "bin", "bin_label", "n", "errors", "error_rate", "loss_sum", "mean_loss",
        "mean_confidence", "coverage",
    ).sort("bin")


def _feed_bins(confidence: np.ndarray, loss: np.ndarray, top_miss: np.ndarray, width: float) -> pl.DataFrame:
    frame = pl.DataFrame({"confidence": confidence, "loss": loss, "top_miss": top_miss}).with_columns(
        pl.Series("bin", confidence_bins(confidence, width))
    )
    grouped = frame.group_by("bin").agg(
        n=pl.len(), errors=pl.col("top_miss").sum(), error_rate=pl.col("top_miss").mean(),
        loss_sum=pl.col("loss").sum(), mean_loss=pl.col("loss").mean(),
        mean_confidence=pl.col("confidence").mean(),
    )
    full = pl.DataFrame({"bin": np.arange(int(round(1 / width)))})
    return full.join(grouped, on="bin", how="left").with_columns(
        pl.col("n", "errors").fill_null(0),
        pl.col("error_rate", "loss_sum", "mean_loss", "mean_confidence").fill_null(0.0),
        pl.col("bin").map_elements(lambda i: bin_label(int(i), width), return_dtype=pl.String).alias("bin_label"),
    ).with_columns(pl.lit("feed").alias("mode")).select(
        "mode", "bin", "bin_label", "n", "errors", "error_rate", "loss_sum", "mean_loss",
        "mean_confidence",
    ).sort("bin")


def _summary(mode: str, confidence: np.ndarray, error: np.ndarray, loss: np.ndarray,
             probability: np.ndarray | None = None, covered: np.ndarray | None = None) -> dict:
    out = {
        "mode": mode, "n": int(len(confidence)), "errors": int(error.sum()),
        "error_rate": float(error.mean()), "loss_sum": float(loss.sum()),
        "mean_loss": float(loss.mean()), "mean_confidence": float(confidence.mean()),
        "confidence_error_spearman": spearman_correlation(confidence, error),
    }
    if probability is not None:
        out["brier"] = brier_score(error, probability)
        out["ece"] = expected_calibration_error(error, probability)
    if covered is not None:
        out["coverage"] = float(covered.mean())
    return out


def _ensemble_confidence(cfg: Config, frame: pl.DataFrame) -> np.ndarray | None:
    base_run = cfg.uncertainty_v2["base_run"]
    config = json.loads((run_dir(base_run) / "config.json").read_text())
    members = config.get("blend", {}).get("members") or []
    if len(members) < 2:
        return None
    scores = None
    for k, member in enumerate(members):
        part = pl.read_parquet(run_dir(member) / "val_pred.parquet").select(
            "feed_id", "item_id", pl.col("score").alias(f"s{k}")
        )
        scores = part if scores is None else scores.join(part, on=["feed_id", "item_id"], how="inner")
    scores = scores.with_columns(
        *[
            ((pl.col(f"s{k}") - pl.col(f"s{k}").mean().over("feed_id"))
             / pl.when(pl.col(f"s{k}").std(ddof=0).over("feed_id") > 0)
             .then(pl.col(f"s{k}").std(ddof=0).over("feed_id")).otherwise(1.0)).alias(f"z{k}")
            for k in range(len(members))
        ]
    )
    joined = frame.select("feed_id", "item_id").join(scores, on=["feed_id", "item_id"], how="left", maintain_order="left")
    if joined["z0"].null_count():
        return None
    z = joined.select([f"z{k}" for k in range(len(members))]).to_numpy()
    spread = z.std(axis=1)
    scale = float(np.quantile(spread, 0.99)) or 1.0
    return np.clip(1.0 - spread / (2.0 * scale), 0.0, 1.0)


def train_uncertainty_v2(cfg: Config) -> dict:
    out, sink, seed = prepare_run(cfg)
    started = time.time()
    ucfg = cfg.uncertainty_v2
    base_run = ucfg["base_run"]
    folds = int(ucfg.get("folds", 5))
    width = float(ucfg.get("bin_width", 0.05))
    threshold = float(ucfg.get("error_threshold", 0.5))
    modes = list(ucfg.get("modes", ["error", "topk10", "topk30", "abs_error", "feed", "ensemble"]))
    q_level = float(ucfg.get("quantile", 0.9))

    base = pl.read_parquet(run_dir(base_run) / "val_pred.parquet").select(
        "feed_id", "item_id", pl.col("score").alias("base_score")
    )
    val = load_table("val", cfg.data)
    frame = val.frame.select("feed_id", "item_id", "user_id", "target").join(
        base, on=["feed_id", "item_id"], how="left", maintain_order="left"
    )
    if frame["base_score"].null_count():
        raise ValueError(f"{base_run}: {frame['base_score'].null_count()} val rows have no score")
    target = frame["target"].to_numpy().astype(np.float32)
    feed = frame["feed_id"].to_numpy()
    users = frame["user_id"].to_numpy()
    scores = frame["base_score"].to_numpy().astype(np.float32)
    percentile = rank_percentiles(scores, feed)
    rank = rank_positions(scores, feed)
    residual = target - percentile
    metric_loss = ndcg_loss_attribution(target, scores, feed)
    base_metrics = ndcg_report(feed, scores, target)
    X = np.column_stack([val.X, scores, percentile]).astype(np.float32, copy=False)
    features = [*val.features, "base_score", "rank_percentile"]
    fold = user_folds(users, folds, int(ucfg.get("seed", 0)))

    candidate_conf: dict[str, np.ndarray] = {}
    candidate_prob: dict[str, np.ndarray] = {}
    candidate_cover: dict[str, np.ndarray] = {}
    for mode in modes:
        if mode in {"error", "topk10", "topk30", "abs_error", "ensemble"}:
            candidate_conf[mode] = np.empty(len(frame), np.float32)
    fit_started = time.time()
    for k in range(folds):
        fit, held = fold != k, fold == k
        inner = user_folds(users[fit], 5, int(ucfg.get("seed", 0)) + 100)
        train = np.zeros(len(frame), bool)
        calib = np.zeros(len(frame), bool)
        train[fit] = inner != 0
        calib[fit] = inner == 0
        for mode in modes:
            if mode == "error":
                label = (np.abs(residual) > threshold).astype(np.float32)
                p = _fit_binary(X, label, features, train, calib, held, cfg, seed + k)
                candidate_prob[mode] = np.zeros(len(frame), np.float32) if mode not in candidate_prob else candidate_prob[mode]
                candidate_prob[mode][held] = p
                candidate_conf[mode][held] = 1.0 - p
            elif mode in {"topk10", "topk30"}:
                kk = int(mode[4:])
                label = ((target == 1) & (rank <= kk)).astype(np.float32)
                p = _fit_binary(X, label, features, train, calib, held, cfg, seed + k)
                candidate_prob.setdefault(mode, np.zeros(len(frame), np.float32))[held] = 1.0 - p
                candidate_conf[mode][held] = p  # confidence = P(true positive in top-k)
            elif mode == "abs_error":
                upper = _fit_abs(X, residual, features, train, calib, held, cfg, seed + k)
                candidate_cover.setdefault(mode, np.zeros(len(frame), bool))[held] = np.abs(residual[held]) <= upper
                candidate_conf[mode][held] = 1.0 - upper
        logger.info(f"uncertainty v2 fold {k + 1}/{folds}: {time.time() - fit_started:.0f}s")

    # Feed-level model. Candidate X is kept as a matrix; build feed aggregates from the
    # feature frame without duplicating all candidate feature columns in `frame`.
    frame = frame.with_columns(pl.Series("percentile", percentile))
    feed_base = frame.group_by("feed_id").agg(
        pl.len().alias("feed_size"), pl.col("user_id").first().alias("user_id"),
        pl.col("base_score").mean().alias("score_mean"), pl.col("base_score").std().alias("score_std"),
        pl.col("percentile").mean().alias("percentile_mean"),
    )
    feed_features = val.frame.select("feed_id", *val.features).group_by("feed_id").agg(
        *[pl.col(c).mean().alias(f"{c}_mean") for c in val.features],
        *[pl.col(c).max().alias(f"{c}_max") for c in val.features],
    )
    feed_frame = feed_base.join(feed_features, on="feed_id", how="left", maintain_order="left").sort("feed_id")
    feed_ids, feed_loss, top_miss = feed_ndcg_loss(target, scores, feed)
    feed_frame = feed_frame.join(pl.DataFrame({"feed_id": feed_ids, "feed_loss": feed_loss, "top_miss": top_miss}),
                                 on="feed_id", how="left", maintain_order="left")
    feed_X = feed_frame.select([c for c in feed_frame.columns if c not in {"feed_id", "user_id", "feed_loss", "top_miss"}]).to_numpy().astype(np.float32)
    fusers = feed_frame["user_id"].to_numpy()
    ff = user_folds(fusers, folds, int(ucfg.get("seed", 0)))
    feed_conf = np.empty(len(feed_frame), np.float32)
    for k in range(folds):
        fit, held = ff != k, ff == k
        inner = user_folds(fusers[fit], 5, int(ucfg.get("seed", 0)) + 200)
        train = np.zeros(len(feed_frame), bool); calib = np.zeros(len(feed_frame), bool)
        train[fit] = inner != 0; calib[fit] = inner == 0
        label = (feed_loss > 0.5).astype(np.float32)
        p = _fit_binary(feed_X, label, [c for c in feed_frame.columns if c not in {"feed_id", "user_id", "feed_loss", "top_miss"}], train, calib, held, cfg, seed + k)
        feed_conf[held] = 1.0 - p

    if "ensemble" in modes:
        ens = _ensemble_confidence(cfg, frame)
        if ens is not None:
            candidate_conf["ensemble"] = ens
        else:
            modes.remove("ensemble")

    # Build summaries and CSVs.
    summaries, bins_frames = [], []
    for mode in [m for m in modes if m in candidate_conf]:
        conf = candidate_conf[mode]
        if mode.startswith("topk"):
            error = ~((target == 1) & (rank <= int(mode[4:])))
        else:
            error = np.abs(residual) > threshold
        prob = candidate_prob.get(mode)
        covered = candidate_cover.get(mode)
        summaries.append(_summary(mode, conf, error, metric_loss, prob, covered))
        bins_frames.append(_candidate_bins(mode, conf, error, metric_loss, covered, width))
    if "feed" in modes:
        bad_feed = feed_loss > 0.5
        summaries.append(_summary("feed", feed_conf, bad_feed, feed_loss))
        feed_bins = _feed_bins(feed_conf, feed_loss, top_miss, width)
        feed_bins.write_csv(out / "uncertainty_v2_feed_bins.csv")
    else:
        feed_bins = pl.DataFrame()
    all_bins = pl.concat(bins_frames + ([feed_bins] if feed_bins.height else []), how="diagonal_relaxed")
    all_bins.write_csv(out / "uncertainty_v2_bins.csv")
    (out / "uncertainty_v2.json").write_text(json.dumps(summaries, indent=2) + "\n")
    _write_report(out / "uncertainty_v2_report.md", summaries, all_bins)

    results = {
        "experiment": cfg.experiment.id, "hypothesis": cfg.experiment.get("hypothesis"),
        "finished": time.strftime("%Y-%m-%dT%H:%M:%S"), "git": git_state(),
        "feature_version": cfg.data.feature_version,
        "train": {"rows": len(frame), "feeds": len(feed_frame), "folds": folds, "base_run": base_run},
        "best_step": int(ucfg.get("num_boost_round", 120)), "val": base_metrics,
        "n_features": len(features), "train_time_sec": round(time.time() - fit_started),
        "uncertainty_v2": summaries,
    }
    (out / "results.json").write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n")
    _write_readme(cfg, results, summaries)
    update_hypotheses(REPO_ROOT)
    logger.remove(sink)
    logger.info(f"RESULT {cfg.experiment.id}: base NDCG={base_metrics['ndcg']:.5f}, modes={len(summaries)}")
    return results


def _write_report(path: Path, summaries: list[dict], bins: pl.DataFrame) -> None:
    lines = ["# Uncertainty v2 — калиброванные ошибки и top-k", "",
             "> Все модели используют OOF по пользователям; калибровка — на отдельной внутренней части.",
             "", "## Сводка", "",
             "| mode | n | errors | error rate | loss sum | mean loss | mean confidence | Brier | ECE | coverage | Spearman(conf,error) |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for s in summaries:
        lines.append(
            f"| {s['mode']} | {s['n']:,} | {s['errors']:,} | {s['error_rate']:.2%} | {s['loss_sum']:.2f} | "
            f"{s['mean_loss']:.4f} | {s['mean_confidence']:.4f} | {s.get('brier', float('nan')):.4f} | "
            f"{s.get('ece', float('nan')):.4f} | {s.get('coverage', float('nan')):.4f} | "
            f"{s['confidence_error_spearman']:+.4f} |"
        )
    for mode in bins["mode"].unique(maintain_order=True):
        part = bins.filter(pl.col("mode") == mode).sort("bin")
        lines += ["", f"## {mode}: 5% bins", "",
                  "| bin | n | errors | error rate | loss sum | mean loss | mean confidence | coverage |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|"]
        for r in part.iter_rows(named=True):
            lines.append(
                f"| {r['bin_label']} | {int(r['n']):,} | {int(r['errors']):,} | {r['error_rate']:.2%} | "
                f"{r['loss_sum']:.2f} | {r['mean_loss']:.4f} | {r['mean_confidence']:.4f} | {(r['coverage'] if r.get('coverage') is not None else 0.0):.2%} |"
            )
    path.write_text("\n".join(lines) + "\n")


def _write_readme(cfg: Config, results: dict, summaries: list[dict]) -> None:
    path = Path(cfg._path).parent / "README.md"
    if not path.exists():
        return
    text = set_frontmatter(path.read_text(), {
        "status": "done", "val_ndcg": results["val"]["ndcg"], "delta": None, "delta_ci95": None,
    })
    rows = ["| mode | errors | error rate | loss sum | mean loss | mean confidence | Brier | ECE | coverage |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for s in summaries:
        rows.append(
            f"| {s['mode']} | {s['errors']:,} | {s['error_rate']:.2%} | {s['loss_sum']:.2f} | "
            f"{s['mean_loss']:.4f} | {s['mean_confidence']:.4f} | {s.get('brier', float('nan')):.4f} | "
            f"{s.get('ece', float('nan')):.4f} | {s.get('coverage', float('nan')):.4f} |"
        )
    body = "\n".join([
        f"_Обновлено автоматически: {results['finished']}, commit `{results['git']['commit'][:7]}`_",
        "", f"Base val NDCG: **{results['val']['ndcg']:.5f}**; base: `{results['train']['base_run']}`.",
        "", *rows, "", "Полные 5%-таблицы: `uncertainty_v2_report.md` и `uncertainty_v2_bins.csv`.",
    ])
    if START in text and END in text:
        head, rest = text.split(START, 1)
        _, tail = rest.split(END, 1)
        text = f"{head}{START}\n{body}\n{END}{tail}"
    path.write_text(text)
