"""Uncertainty-driven feed routing and risk-gated rerank (H-044).

Post-hoc experiment over existing OOF predictions:
  * feed risk = mean candidate risk from H-040;
  * feed-risk bins versus actual 1-NDCG;
  * gate: choose stage2 vs base by feed risk, threshold chosen on the other folds;
  * weighted blend: per-candidate weight of stage2 grows with risk;
  * risk-gated rerank: penalise risk only inside the base top-k.
All evaluations are OOF by user folds; no model is retrained.
"""
import json
import time
from pathlib import Path

import numpy as np
import polars as pl
from loguru import logger

from ..core.config import Config
from ..core.frontmatter import set_frontmatter
from ..core.paths import REPO_ROOT, run_dir
from ..features.tabular import load_table
from ..metrics import ndcg, ndcg_per_feed, ndcg_report, paired_bootstrap
from ..tracking.hypotheses import update as update_hypotheses
from ..uncertainty import confidence_bins, rank_percentiles
from .cv import user_folds
from .runner import git_state, prepare_run

START, END = "<!-- results:start -->", "<!-- results:end -->"


def _z(values, feed):
    return pl.DataFrame({"feed_id": feed, "v": values}).with_columns(
        pl.when(pl.col("v").std(ddof=0).over("feed_id") > 0)
        .then((pl.col("v") - pl.col("v").mean().over("feed_id")) / pl.col("v").std(ddof=0).over("feed_id"))
        .otherwise(0.0).alias("z")
    )["z"].to_numpy()


def _feed_loss(feed, score, target):
    ids, values = ndcg_per_feed(feed, score, target)
    return ids, 1.0 - values


def _feed_bins(feed_ids, feed_loss, feed_risk, width):
    # Equal-frequency bins: mean feed risk is small (~0.01), so absolute 5% bins would
    # put every feed into the first bucket. Quantile bins keep the 5% groups comparable.
    frame = pl.DataFrame({"feed_id": feed_ids, "loss": feed_loss, "risk": feed_risk})
    edges = np.quantile(frame["risk"].to_numpy(), np.linspace(0, 1, int(round(1 / width)) + 1))
    edges = np.maximum.accumulate(edges + np.arange(len(edges)) * 1e-12)
    bin = np.clip(np.searchsorted(edges[1:], frame["risk"].to_numpy(), side="left"), 0,
                  int(round(1 / width)) - 1)
    frame = frame.with_columns(pl.Series("bin", bin))
    grouped = frame.group_by("bin").agg(
        n=pl.len(), bad=(pl.col("loss") > 0.5).sum(), bad_rate=(pl.col("loss") > 0.5).mean(),
        loss_sum=pl.col("loss").sum(), mean_loss=pl.col("loss").mean(), mean_risk=pl.col("risk").mean(),
    )
    full = pl.DataFrame({"bin": np.arange(int(round(1 / width)))})
    return full.join(grouped, on="bin", how="left").with_columns(
        pl.col("n", "bad").fill_null(0),
        pl.col("bad_rate", "loss_sum", "mean_loss", "mean_risk").fill_null(0.0),
        pl.col("bin").map_elements(lambda i: f"{i * width:.0%}-{(i + 1) * width:.0%}", return_dtype=pl.String).alias("bin_label"),
    ).sort("bin")


def _gate(base, stage, risk, feed, fold, target, thresholds):
    """Choose stage2 when feed risk >= threshold; threshold fitted on other folds."""
    chosen = []
    out = base.copy()
    feed_risk = pl.DataFrame({"feed_id": feed, "risk": risk}).group_by("feed_id").agg(pl.col("risk").mean()).sort("feed_id")
    risk_map = dict(zip(feed_risk["feed_id"].to_list(), feed_risk["risk"].to_list()))
    risk_row = np.array([risk_map[int(f)] for f in feed])
    for k in range(int(fold.max()) + 1):
        fit, held = fold != k, fold == k
        best_t, best_v = float(np.median(risk_row[fit])), -np.inf
        for t in thresholds:
            candidate = np.where(risk_row >= t, stage, base)
            v = ndcg(feed[fit], candidate[fit], target[fit])
            if v > best_v:
                best_t, best_v = float(t), v
        out[held] = np.where(risk_row[held] >= best_t, stage[held], base[held])
        chosen.append({"fold": k, "threshold": best_t, "fit_ndcg": best_v})
    return out, chosen


def _weighted(base, stage, risk, feed, fold, target, betas):
    base_z, stage_z, risk_z = _z(base, feed), _z(stage, feed), _z(risk, feed)
    out = base_z.copy()
    chosen = []
    for k in range(int(fold.max()) + 1):
        fit, held = fold != k, fold == k
        best_b, best_v = 0.0, -np.inf
        for beta in betas:
            w = np.clip(0.5 + beta * risk_z, 0.0, 1.0)
            candidate = (1 - w) * base_z + w * stage_z
            v = ndcg(feed[fit], candidate[fit], target[fit])
            if v > best_v:
                best_b, best_v = float(beta), v
        w = np.clip(0.5 + best_b * risk_z, 0.0, 1.0)
        out[held] = ((1 - w) * base_z + w * stage_z)[held]
        chosen.append({"fold": k, "beta": best_b, "fit_ndcg": best_v})
    return out, chosen


def _risk_gated(base, risk, feed, fold, target, topk, lambdas):
    base_z, risk_z = _z(base, feed), _z(risk, feed)
    out = base_z.copy()
    chosen = []
    for k in range(int(fold.max()) + 1):
        fit, held = fold != k, fold == k
        best_l, best_v = 0.0, -np.inf
        for lam in lambdas:
            candidate = base_z.copy()
            # top-k by base score per feed; vectorised via percentile is not exact, so use per-feed loops
            for start in _feed_slices(feed):
                idx = start
                order = idx[np.argsort(-base[idx])]
                candidate[order[:topk]] = base_z[order[:topk]] - lam * risk_z[order[:topk]]
            v = ndcg(feed[fit], candidate[fit], target[fit])
            if v > best_v:
                best_l, best_v = float(lam), v
        candidate = base_z.copy()
        for idx in _feed_slices(feed):
            order = idx[np.argsort(-base[idx])]
            candidate[order[:topk]] = base_z[order[:topk]] - best_l * risk_z[order[:topk]]
        out[held] = candidate[held]
        chosen.append({"fold": k, "lambda": best_l, "fit_ndcg": best_v})
    return out, chosen


def _feed_slices(feed):
    order = np.argsort(feed, kind="stable")
    f = feed[order]
    starts = np.r_[0, np.flatnonzero(f[1:] != f[:-1]) + 1]
    ends = np.r_[starts[1:], len(f)]
    return [order[s:e] for s, e in zip(starts, ends)]


def train_uncertainty_v4(cfg: Config) -> dict:
    out, sink, seed = prepare_run(cfg)
    started = time.time()
    u = cfg.uncertainty_v4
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
    fold = user_folds(users, int(u.get("folds", 5)), int(u.get("seed", 0)))
    base_metrics = ndcg_report(feed, base_s, target)
    stage_metrics = ndcg_report(feed, stage_s, target)
    ids, loss = _feed_loss(feed, base_s, target)
    feed_risk = pl.DataFrame({"feed_id": feed, "risk": risk_s}).group_by("feed_id").agg(pl.col("risk").mean()).sort("feed_id")
    bins = _feed_bins(ids, loss, feed_risk["risk"].to_numpy(), float(u.get("bin_width", 0.05)))
    bins.write_csv(out / "feed_risk_bins.csv")

    thresholds = [float(v) for v in u.get("risk_thresholds", np.quantile(risk_s, np.linspace(0.05, 0.95, 19)).tolist())]
    gated, gate_choice = _gate(base_s, stage_s, risk_s, feed, fold, target, thresholds)
    weighted, weight_choice = _weighted(base_s, stage_s, risk_s, feed, fold, target,
                                        [float(v) for v in u.get("beta_grid", [-1, -0.5, -0.2, 0, 0.2, 0.5, 1])])
    gated_topk, topk_choice = _risk_gated(base_s, risk_s, feed, fold, target, int(u.get("topk", 30)),
                                          [float(v) for v in u.get("lambda_grid", [0, 0.05, 0.1, 0.2, 0.3, 0.5, 1])])
    results_modes = {}
    for name, score, choice in (("gate", gated, gate_choice), ("weighted_blend", weighted, weight_choice),
                                ("risk_gated_topk", gated_topk, topk_choice)):
        m = ndcg_report(feed, score, target)
        d = paired_bootstrap(feed, base_s, score, target, seed=seed)
        results_modes[name] = {"val": m, "vs_base": d,
                               "vs_stage2": paired_bootstrap(feed, stage_s, score, target, seed=seed),
                               "choice": choice}
    overall = {"base": base_metrics, "stage2": stage_metrics, "modes": results_modes}
    (out / "uncertainty_v4.json").write_text(json.dumps(overall, indent=2) + "\n")
    results = {
        "experiment": cfg.experiment.id, "hypothesis": cfg.experiment.get("hypothesis"),
        "finished": time.strftime("%Y-%m-%dT%H:%M:%S"), "git": git_state(),
        "feature_version": cfg.data.feature_version,
        "train": {"rows": len(frame), "feeds": len(np.unique(feed)), "folds": int(u.get("folds", 5)),
                  "base_run": base_run, "stage2_run": stage_run},
        "best_step": 0, "val": base_metrics, "n_features": len(val.features),
        "train_time_sec": round(time.time() - started), "uncertainty_v4": overall,
    }
    (out / "results.json").write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n")
    _write_readme(cfg, results, overall, bins)
    update_hypotheses(REPO_ROOT)
    logger.remove(sink)
    logger.info(f"RESULT {cfg.experiment.id}: base={base_metrics['ndcg']:.5f}, stage2={stage_metrics['ndcg']:.5f}")
    return results


def _write_readme(cfg: Config, results: dict, overall: dict, bins: pl.DataFrame) -> None:
    path = Path(cfg._path).parent / "README.md"
    if not path.exists():
        return
    text = set_frontmatter(path.read_text(), {"status": "done", "val_ndcg": results["val"]["ndcg"], "delta": None,
                                               "delta_ci95": None})
    lines = [f"_Обновлено автоматически: {results['finished']}, commit `{results['git']['commit'][:7]}`_", "",
             f"Base NDCG: **{overall['base']['ndcg']:.5f}**; stage2: **{overall['stage2']['ndcg']:.5f}**.", "",
             "| Mode | NDCG | Δ к base | 95% CI |", "|---|---:|---:|---|"]
    for name, r in overall["modes"].items():
        d = r["vs_base"]
        lines.append(f"| {name} | **{r['val']['ndcg']:.5f}** | {d['delta']:+.5f} | "
                     f"[{d['ci95'][0]:+.5f}, {d['ci95'][1]:+.5f}] |")
    lines += ["", "### Feed-risk bins (actual feed NDCG-loss)", "",
              "| bin | feeds | bad feeds | bad rate | loss sum | mean loss | mean risk |",
              "|---|---:|---:|---:|---:|---:|---:|"]
    for r in bins.iter_rows(named=True):
        lines.append(f"| {r['bin_label']} | {int(r['n']):,} | {int(r['bad']):,} | {r['bad_rate']:.2%} | "
                     f"{r['loss_sum']:.2f} | {r['mean_loss']:.4f} | {r['mean_risk']:.4f} |")
    body = "\n".join(lines)
    if START in text and END in text:
        head, rest = text.split(START, 1)
        _, tail = rest.split(END, 1)
        text = f"{head}{START}\n{body}\n{END}{tail}"
    path.write_text(text)
