"""Post-hoc position/rank uncertainty (config key `uncertainty`).

Input is a finished base ranker: its val scores are joined to the val feature table.
The target is `r = target - within_feed_percentile(score)`. Five user folds train two
LightGBM quantile models per fold (q_low/q_high) and predict OOF intervals, so no row
sees its own residual. The output is confidence = 1 - width/2 and 5%-binned diagnostics.

The experiment does not change the ranking; it measures whether confidence identifies
position errors and NDCG loss. Test-time use would require the same cross-fitting on
train (or a base test_pred + quantile models), which is deliberately not done here.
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
from ..metrics import ndcg_report
from ..tracking.hypotheses import update as update_hypotheses
from ..uncertainty import (
    bin_label,
    confidence_bins,
    confidence_from_quantiles,
    feed_ndcg_loss,
    ndcg_loss_attribution,
    pinball_loss,
    rank_percentiles,
    spearman_correlation,
)
from .cv import user_folds
from .runner import git_state, prepare_run

START, END = "<!-- results:start -->", "<!-- results:end -->"
BINS = 20


def _quantile_model(X: np.ndarray, y: np.ndarray, features: list[str], quantile: float,
                    cfg: Config, seed: int):
    params = {
        "objective": "quantile", "alpha": quantile, "metric": "quantile",
        "learning_rate": cfg.uncertainty.get("learning_rate", 0.05),
        "num_leaves": cfg.uncertainty.get("num_leaves", 31),
        "min_data_in_leaf": cfg.uncertainty.get("min_data_in_leaf", 200),
        "feature_fraction": 0.8, "bagging_fraction": 0.8, "bagging_freq": 1,
        "lambda_l2": 10.0, "num_threads": cfg.model.params.get("num_threads", 14),
        "verbose": -1, "seed": seed,
    }
    dataset = lgb.Dataset(X, y, feature_name=features, free_raw_data=True)
    return lgb.train(params, dataset, num_boost_round=int(cfg.uncertainty.get("num_boost_round", 100)))


def _bins(frame: pl.DataFrame, value: str, width: float) -> pl.DataFrame:
    full = pl.DataFrame({"bin": np.arange(int(round(1 / width)))})
    if frame.height == 0:
        return full.with_columns(pl.lit(0).alias("rows"))
    return full.join(frame, on="bin", how="left").with_columns(
        pl.col("bin").map_elements(lambda i: bin_label(int(i), width), return_dtype=pl.String).alias("bin_label")
    ).sort("bin")


def train_uncertainty(cfg: Config) -> dict:
    out, sink, seed = prepare_run(cfg)
    started = time.time()
    ucfg = cfg.uncertainty
    base_run = ucfg["base_run"]
    folds = int(ucfg.get("folds", 5))
    q_low_level, q_high_level = (float(q) for q in ucfg.get("quantiles", [0.1, 0.9]))
    width = float(ucfg.get("bin_width", 0.05))

    base_path = run_dir(base_run) / "val_pred.parquet"
    if not base_path.exists():
        raise FileNotFoundError(f"{base_path}: run the base experiment first")
    base = pl.read_parquet(base_path).select("feed_id", "item_id", pl.col("score").alias("base_score"))
    val = load_table("val", cfg.data)
    frame = val.frame.select("feed_id", "item_id", "user_id", "target").join(
        base, on=["feed_id", "item_id"], how="left", maintain_order="left"
    )
    if frame["base_score"].null_count():
        raise ValueError(f"{base_run}: {frame['base_score'].null_count()} val rows have no score")
    if frame.height != val.frame.height:
        raise ValueError("base scores changed the val row count")

    feed = frame["feed_id"].to_numpy()
    target = frame["target"].to_numpy().astype(np.float32)
    scores = frame["base_score"].to_numpy().astype(np.float32)
    users = frame["user_id"].to_numpy()
    percentile = rank_percentiles(scores, feed)
    residual = target - percentile
    X = np.column_stack([val.X, scores, percentile]).astype(np.float32, copy=False)
    features = [*val.features, "base_score", "rank_percentile"]
    fold = user_folds(users, folds, int(ucfg.get("seed", 0)))

    q_low = np.empty(len(frame), np.float32)
    q_high = np.empty(len(frame), np.float32)
    fit_started = time.time()
    for k in range(folds):
        fit_mask, held = fold != k, fold == k
        for level, target_array in ((q_low_level, q_low), (q_high_level, q_high)):
            model = _quantile_model(X[fit_mask], residual[fit_mask], features, level, cfg, seed + k)
            target_array[held] = np.asarray(model.predict(X[held]), np.float32)
        logger.info(f"uncertainty fold {k + 1}/{folds}: held {int(held.sum()):,}, "
                    f"{time.time() - fit_started:.0f}s")

    q_low = np.clip(q_low, -1.0, 1.0)
    q_high = np.clip(q_high, -1.0, 1.0)
    width_values = np.clip(q_high - q_low, 0.0, 2.0)
    confidence = confidence_from_quantiles(q_low, q_high)
    covered = (residual >= q_low) & (residual <= q_high)
    rank_error = np.abs(residual)
    metric_loss = ndcg_loss_attribution(target, scores, feed)
    feed_ids, feed_loss, top_miss = feed_ndcg_loss(target, scores, feed)
    base_metrics = ndcg_report(feed, scores, target)

    pred = pl.DataFrame({
        "feed_id": feed, "item_id": frame["item_id"].to_numpy(), "score": scores,
        "rank_percentile": percentile, "residual": residual,
        "q_low": q_low, "q_high": q_high, "width": width_values, "confidence": confidence,
        "covered": covered, "rank_error": rank_error, "metric_loss": metric_loss,
    }).with_columns(pl.Series("bin", confidence_bins(confidence, width)))
    pred.write_parquet(out / "uncertainty_pred.parquet")

    candidate_counts = pred.group_by("bin").agg(
        candidates=pl.len(),
        errors=(pl.col("rank_error") > 0.5).sum(),
        error_rate=(pl.col("rank_error") > 0.5).mean(),
        metric_loss_sum=pl.col("metric_loss").sum(),
        mean_metric_loss=pl.col("metric_loss").mean(),
        mean_rank_error=pl.col("rank_error").mean(),
        mean_width=pl.col("width").mean(),
        coverage=pl.col("covered").mean(),
    )
    candidate_bins = _bins(candidate_counts, "bin", width).with_columns(
        pl.col("candidates", "errors").fill_null(0),
        pl.col("error_rate", "metric_loss_sum", "mean_metric_loss", "mean_rank_error",
               "mean_width", "coverage").fill_null(0.0),
    ).select("bin", "bin_label", "candidates", "errors", "error_rate", "metric_loss_sum",
             "mean_metric_loss", "mean_rank_error", "mean_width", "coverage")
    candidate_bins.write_csv(out / "uncertainty_bins.csv")

    feed_confidence = pred.group_by("feed_id").agg(pl.col("confidence").mean().alias("confidence"))
    feeds = pl.DataFrame({"feed_id": feed_ids, "ndcg_loss": feed_loss, "top1_miss": top_miss}).join(
        feed_confidence, on="feed_id", how="left", maintain_order="left"
    )
    feeds = feeds.with_columns(pl.Series("bin", confidence_bins(feeds["confidence"].to_numpy(), width)))
    feed_counts = feeds.group_by("bin").agg(
        feeds=pl.len(), top1_misses=pl.col("top1_miss").sum(),
        ndcg_loss_sum=pl.col("ndcg_loss").sum(), mean_ndcg_loss=pl.col("ndcg_loss").mean(),
        mean_confidence=pl.col("confidence").mean(),
    )
    feed_bins = _bins(feed_counts, "bin", width).with_columns(
        pl.col("feeds", "top1_misses").fill_null(0),
        pl.col("ndcg_loss_sum", "mean_ndcg_loss", "mean_confidence").fill_null(0.0),
    ).select("bin", "bin_label", "feeds", "top1_misses", "ndcg_loss_sum", "mean_ndcg_loss", "mean_confidence")
    feed_bins.write_csv(out / "uncertainty_feed_bins.csv")

    errors = int((rank_error > 0.5).sum())
    overall = {
        "base_run": base_run, "folds": folds, "quantiles": [q_low_level, q_high_level],
        "base_val_ndcg": float(base_metrics["ndcg"]), "coverage": float(covered.mean()),
        "pinball_low": float(pinball_loss(residual, q_low, q_low_level).mean()),
        "pinball_high": float(pinball_loss(residual, q_high, q_high_level).mean()),
        "mean_width": float(width_values.mean()), "mean_confidence": float(confidence.mean()),
        "candidates": len(frame), "candidate_errors": errors,
        "candidate_error_rate": errors / len(frame),
        "metric_loss_sum": float(metric_loss.sum()), "mean_metric_loss": float(metric_loss.mean()),
        "mean_rank_error": float(rank_error.mean()),
        "width_error_spearman": spearman_correlation(width_values, rank_error),
        "feeds": len(feed_ids), "top1_misses": int(top_miss.sum()),
        "mean_feed_loss": float(feed_loss.mean()),
    }
    (out / "uncertainty.json").write_text(json.dumps(overall, indent=2) + "\n")

    results = {
        "experiment": cfg.experiment.id, "hypothesis": cfg.experiment.get("hypothesis"),
        "started": time.strftime("%Y-%m-%dT%H:%M:%S"), "finished": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "git": git_state(), "feature_version": cfg.data.feature_version,
        "train": {"rows": len(frame), "feeds": len(feed_ids), "folds": folds, "base_run": base_run},
        "best_step": int(ucfg.get("num_boost_round", 100)), "val": base_metrics,
        "n_features": len(features), "train_time_sec": round(time.time() - fit_started),
        "uncertainty": overall,
    }
    (out / "results.json").write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n")
    _write_readme(cfg, results, overall, candidate_bins, feed_bins)
    update_hypotheses(REPO_ROOT)
    logger.remove(sink)
    logger.info(f"RESULT {cfg.experiment.id}: base NDCG={overall['base_val_ndcg']:.5f}, "
                f"coverage={overall['coverage']:.3f}, errors={overall['candidate_errors']:,}")
    return results


def _write_readme(cfg: Config, results: dict, overall: dict, candidate_bins: pl.DataFrame,
                  feed_bins: pl.DataFrame) -> None:
    path = Path(cfg._path).parent / "README.md"
    if not path.exists():
        return
    text = path.read_text()
    text = set_frontmatter(text, {
        "status": "done", "val_ndcg": results["val"]["ndcg"], "delta": None, "delta_ci95": None,
    })
    lines = [
        f"_Обновлено автоматически: {results['finished']}, commit `{results['git']['commit'][:7]}`"
        f"{' (dirty)' if results['git']['dirty'] else ''}, артефакты: `{run_dir(cfg.experiment.id)}`_",
        "",
        "| Метрика | Значение |",
        "|---|---:|",
        f"| base val NDCG | **{overall['base_val_ndcg']:.5f}** |",
        f"| coverage 80% interval | **{overall['coverage']:.2%}** |",
        f"| mean interval width | {overall['mean_width']:.4f} |",
        f"| mean confidence | {overall['mean_confidence']:.4f} |",
        f"| candidates / errors (|r|>0.5) | {overall['candidates']:,} / {overall['candidate_errors']:,} |",
        f"| sum NDCG loss attributed to candidates | {overall['metric_loss_sum']:.4f} |",
        f"| mean candidate rank error | {overall['mean_rank_error']:.4f} |",
        f"| Spearman(width, |r|) | {overall['width_error_spearman']:.4f} |",
        f"| feeds / top-1 misses | {overall['feeds']:,} / {overall['top1_misses']:,} |",
        f"| mean feed NDCG loss | {overall['mean_feed_loss']:.5f} |",
        "",
        "### 5% confidence bins: candidates",
        "",
        "| bin | candidates | errors | error rate | sum NDCG loss | mean NDCG loss | mean rank error | mean width | coverage |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in candidate_bins.iter_rows(named=True):
        lines.append(
            f"| {row['bin_label']} | {int(row['candidates']):,} | {int(row['errors']):,} | "
            f"{row['error_rate']:.2%} | {row['metric_loss_sum']:.4f} | {row['mean_metric_loss']:.4f} | "
            f"{row['mean_rank_error']:.4f} | {row['mean_width']:.4f} | {row['coverage']:.2%} |"
        )
    lines += [
        "",
        "### 5% confidence bins: feeds (mean candidate confidence)",
        "",
        "| bin | feeds | top-1 misses | sum NDCG loss | mean NDCG loss | mean confidence |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for row in feed_bins.iter_rows(named=True):
        lines.append(
            f"| {row['bin_label']} | {int(row['feeds']):,} | {int(row['top1_misses']):,} | "
            f"{row['ndcg_loss_sum']:.4f} | {row['mean_ndcg_loss']:.4f} | {row['mean_confidence']:.4f} |"
        )
    body = "\n".join(lines)
    if START in text and END in text:
        head, rest = text.split(START, 1)
        _, tail = rest.split(END, 1)
        text = f"{head}{START}\n{body}\n{END}{tail}"
    path.write_text(text)
