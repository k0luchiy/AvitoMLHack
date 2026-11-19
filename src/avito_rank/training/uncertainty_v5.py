"""Feed-level uncertainty: risk aggregations and a learned base/stage2 gate (H-045)."""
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
from ..metrics import ndcg, ndcg_per_feed, ndcg_report, paired_bootstrap
from ..tracking.hypotheses import update as update_hypotheses
from ..uncertainty import apply_calibration, isotonic_calibration
from .cv import user_folds
from .runner import git_state, prepare_run

START, END = "<!-- results:start -->", "<!-- results:end -->"


def _feed_slices(feed):
    order = np.argsort(feed, kind="stable")
    f = feed[order]
    starts = np.r_[0, np.flatnonzero(f[1:] != f[:-1]) + 1]
    ends = np.r_[starts[1:], len(f)]
    return [order[s:e] for s, e in zip(starts, ends)]


def _binary(X, y, features, cfg, seed):
    params = {"objective": "binary", "metric": "None", "learning_rate": 0.05, "num_leaves": 15,
              "min_data_in_leaf": 100, "feature_fraction": 0.8, "bagging_fraction": 0.8, "bagging_freq": 1,
              "lambda_l2": 10.0, "num_threads": cfg.model.params.get("num_threads", 14), "verbose": -1,
              "seed": seed, "scale_pos_weight": float((y == 0).sum() / max((y == 1).sum(), 1))}
    return lgb.train(params, lgb.Dataset(X, y, feature_name=features, free_raw_data=True),
                     num_boost_round=int(cfg.uncertainty_v5.get("num_boost_round", 200)))


def _bins(values, loss, width):
    edges = np.quantile(values, np.linspace(0, 1, int(round(1 / width)) + 1))
    edges = np.maximum.accumulate(edges + np.arange(len(edges)) * 1e-12)
    b = np.clip(np.searchsorted(edges[1:], values, side="left"), 0, int(round(1 / width)) - 1)
    frame = pl.DataFrame({"bin": b, "loss": loss, "bad": (loss > 0.5).astype(np.int8)})
    g = frame.group_by("bin").agg(pl.len().alias("n"), pl.col("bad").sum().alias("bad"),
                                  pl.col("bad").mean().alias("bad_rate"), pl.col("loss").sum().alias("loss_sum"),
                                  pl.col("loss").mean().alias("mean_loss"))
    full = pl.DataFrame({"bin": np.arange(int(round(1 / width)))})
    return full.join(g, on="bin", how="left").with_columns(
        pl.col("n", "bad").fill_null(0), pl.col("bad_rate", "loss_sum", "mean_loss").fill_null(0.0),
        pl.col("bin").map_elements(lambda i: f"{i * width:.0%}-{(i + 1) * width:.0%}", return_dtype=pl.String).alias("bin_label")
    ).sort("bin")


def train_uncertainty_v5(cfg: Config) -> dict:
    out, sink, seed = prepare_run(cfg)
    started = time.time()
    u = cfg.uncertainty_v5
    base_run, stage_run, risk_run = u["base_run"], u["stage2_run"], u["risk_run"]
    base = pl.read_parquet(run_dir(base_run) / "val_pred.parquet").select("feed_id", "item_id", pl.col("score").alias("base"))
    stage = pl.read_parquet(run_dir(stage_run) / "val_pred.parquet").select("feed_id", "item_id", pl.col("score").alias("stage"))
    risk = pl.read_parquet(run_dir(risk_run) / "risk_pred.parquet").select("feed_id", "item_id", pl.col("score").alias("risk"))
    val = load_table("val", cfg.data)
    frame = val.frame.select("feed_id", "item_id", "user_id", "target").join(
        base, on=["feed_id", "item_id"], how="left", maintain_order="left"
    ).join(stage, on=["feed_id", "item_id"], how="left").join(risk, on=["feed_id", "item_id"], how="left")
    if frame["base"].null_count() or frame["stage"].null_count() or frame["risk"].null_count():
        raise ValueError("base/stage/risk predictions do not cover val")
    feed, users = frame["feed_id"].to_numpy(), frame["user_id"].to_numpy()
    target = frame["target"].to_numpy()
    base_s, stage_s, risk_s = (frame[c].to_numpy().astype(np.float32) for c in ("base", "stage", "risk"))
    width = float(u.get("bin_width", 0.05))

    # Feed aggregates: mean/max candidate risk, top-10 risk, and mean/max of model features.
    rows = []
    risk_top10 = np.zeros(len(frame), np.float32)
    for idx in _feed_slices(feed):
        order = idx[np.argsort(-base_s[idx])]
        risk_top10[order[:10]] = risk_s[order[:10]]
        risk_top10[idx] = risk_top10[idx]  # all rows assigned; top-10 get actual values, rest 0
    frame = frame.with_columns(pl.Series("risk_top10", risk_top10))
    feed_base = frame.group_by("feed_id").agg(
        pl.len().alias("feed_size"), pl.col("user_id").first().alias("user_id"),
        pl.col("base").mean().alias("base_mean"), pl.col("stage").mean().alias("stage_mean"),
        pl.col("risk").mean().alias("risk_mean"), pl.col("risk").max().alias("risk_max"),
        pl.col("risk").quantile(0.9).alias("risk_p90"), pl.col("risk_top10").max().alias("risk_top10"),
    )
    feed_feat = val.frame.select("feed_id", *val.features).group_by("feed_id").agg(
        *[pl.col(c).mean().alias(f"{c}_mean") for c in val.features],
        *[pl.col(c).max().alias(f"{c}_max") for c in val.features],
    )
    feed_frame = feed_base.join(feed_feat, on="feed_id", how="left", maintain_order="left").sort("feed_id")
    ids, base_loss = ndcg_per_feed(feed, base_s, target)
    _, stage_loss = ndcg_per_feed(feed, stage_s, target)
    ids = np.asarray(ids)
    base_loss, stage_loss = 1 - base_loss, 1 - stage_loss
    feed_frame = feed_frame.with_columns(
        pl.Series("base_loss", base_loss), pl.Series("stage_loss", stage_loss),
        pl.Series("stage_better", (stage_loss < base_loss).astype(np.int8)),
        pl.Series("bad_feed", (base_loss > 0.5).astype(np.int8)),
    )
    feature_cols = [c for c in feed_frame.columns if c not in {"feed_id", "user_id", "base_loss", "stage_loss",
                                                               "stage_better", "bad_feed"}]
    X = feed_frame.select(feature_cols).to_numpy(np.float32) if False else feed_frame.select(feature_cols).to_numpy().astype(np.float32)
    users_f = feed_frame["user_id"].to_numpy()
    fold = user_folds(users_f, int(u.get("folds", 5)), int(u.get("seed", 0)))

    gate_p = np.empty(len(feed_frame), np.float32)
    bad_p = np.empty(len(feed_frame), np.float32)
    for k in range(int(fold.max()) + 1):
        fit, held = fold != k, fold == k
        inner = user_folds(users_f[fit], 5, int(u.get("seed", 0)) + 100)
        train = np.zeros(len(feed_frame), bool); calib = np.zeros(len(feed_frame), bool)
        train[fit] = inner != 0; calib[fit] = inner == 0
        y = feed_frame["stage_better"].to_numpy().astype(np.float32)
        m = _binary(X[train], y[train], feature_cols, cfg, seed + k)
        xs, ys = isotonic_calibration(m.predict(X[calib]), y[calib])
        gate_p[held] = apply_calibration(m.predict(X[held]), xs, ys)
        yb = feed_frame["bad_feed"].to_numpy().astype(np.float32)
        mb = _binary(X[train], yb[train], feature_cols, cfg, seed + k + 100)
        xs, ys = isotonic_calibration(mb.predict(X[calib]), yb[calib])
        bad_p[held] = apply_calibration(mb.predict(X[held]), xs, ys)

    feed_frame = feed_frame.with_columns(pl.Series("gate_p", gate_p), pl.Series("bad_p", bad_p))
    feed_ids = feed_frame["feed_id"].to_numpy()
    gate_by_feed = dict(zip(feed_ids, gate_p))
    gated = np.where(np.array([gate_by_feed[int(f)] for f in feed]) >= 0.5, stage_s, base_s)
    gate_metrics, gate_delta = ndcg_report(feed, gated, target), paired_bootstrap(feed, base_s, gated, target, seed=seed)
    risk_bins = _bins(feed_frame["risk_max"].to_numpy(), feed_frame["base_loss"].to_numpy(), width)
    bad_bins = _bins(bad_p, feed_frame["base_loss"].to_numpy(), width)
    risk_bins.write_csv(out / "feed_risk_max_bins.csv")
    bad_bins.write_csv(out / "feed_bad_bins.csv")

    overall = {
        "base_ndcg": float(ndcg_report(feed, base_s, target)["ndcg"]),
        "stage2_ndcg": float(ndcg_report(feed, stage_s, target)["ndcg"]),
        "gate_ndcg": float(gate_metrics["ndcg"]), "gate_delta": float(gate_delta["delta"]),
        "gate_ci95": gate_delta["ci95"], "gate_stage2_rate": float((gate_p >= 0.5).mean()),
        "gate_accuracy": float(((gate_p >= 0.5) == (feed_frame["stage_better"].to_numpy() == 1)).mean()),
        "risk_max_spearman": float(pl.DataFrame({"risk": feed_frame["risk_max"], "loss": feed_frame["base_loss"]}).select(pl.corr("risk", "loss")).item()),
        "bad_auc": None,
    }
    (out / "uncertainty_v5.json").write_text(json.dumps(overall, indent=2) + "\n")
    results = {
        "experiment": cfg.experiment.id, "hypothesis": cfg.experiment.get("hypothesis"),
        "finished": time.strftime("%Y-%m-%dT%H:%M:%S"), "git": git_state(),
        "feature_version": cfg.data.feature_version,
        "train": {"rows": len(frame), "feeds": len(feed_frame), "folds": int(u.get("folds", 5)),
                  "base_run": base_run, "stage2_run": stage_run},
        "best_step": 0, "val": ndcg_report(feed, base_s, target), "n_features": len(val.features),
        "train_time_sec": round(time.time() - started), "uncertainty_v5": overall,
    }
    (out / "results.json").write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n")
    _write_readme(cfg, results, overall, risk_bins, bad_bins)
    update_hypotheses(REPO_ROOT)
    logger.remove(sink)
    logger.info(f"RESULT {cfg.experiment.id}: base={overall['base_ndcg']:.5f}, stage2={overall['stage2_ndcg']:.5f}, gate={overall['gate_ndcg']:.5f}")
    return results


def _write_readme(cfg: Config, results: dict, overall: dict, risk_bins: pl.DataFrame, bad_bins: pl.DataFrame) -> None:
    path = Path(cfg._path).parent / "README.md"
    if not path.exists():
        return
    text = set_frontmatter(path.read_text(), {"status": "done", "val_ndcg": results["val"]["ndcg"], "delta": None,
                                               "delta_ci95": None})
    lines = [f"_Обновлено автоматически: {results['finished']}, commit `{results['git']['commit'][:7]}`_", "",
             f"Base: **{overall['base_ndcg']:.5f}**; stage2: **{overall['stage2_ndcg']:.5f}**; "
             f"learned gate: **{overall['gate_ndcg']:.5f}**.", "",
             f"Gate Δ к base: **{overall['gate_delta']:+.5f}** "
             f"[{overall['gate_ci95'][0]:+.5f}, {overall['gate_ci95'][1]:+.5f}]; "
             f"stage2 chosen {overall['gate_stage2_rate']:.1%}, accuracy {overall['gate_accuracy']:.1%}.", "",
             "### Feed bad-loss bins (P(loss>0.5))", "",
             "| bin | feeds | bad | bad rate | loss sum | mean loss |", "|---|---:|---:|---:|---:|---:|"]
    for r in bad_bins.iter_rows(named=True):
        lines.append(f"| {r['bin_label']} | {int(r['n']):,} | {int(r['bad']):,} | {r['bad_rate']:.2%} | "
                     f"{r['loss_sum']:.2f} | {r['mean_loss']:.4f} |")
    lines += ["", "### Max-risk bins", "", "| bin | feeds | bad | bad rate | loss sum | mean loss |",
              "|---|---:|---:|---:|---:|---:|"]
    for r in risk_bins.iter_rows(named=True):
        lines.append(f"| {r['bin_label']} | {int(r['n']):,} | {int(r['bad']):,} | {r['bad_rate']:.2%} | "
                     f"{r['loss_sum']:.2f} | {r['mean_loss']:.4f} |")
    body = "\n".join(lines)
    if START in text and END in text:
        head, rest = text.split(START, 1)
        _, tail = rest.split(END, 1)
        text = f"{head}{START}\n{body}\n{END}{tail}"
    path.write_text(text)
