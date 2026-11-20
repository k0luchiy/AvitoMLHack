"""Post-hoc routing experiments for H-053/H-054.

Select between base and stage2 scores using signals available on val/test:
  * expected number of positives from a binary relevance model (H-054);
  * disagreement between base and stage2 inside the top-k (H-053);
  * the same disagreement restricted to large feeds.

All thresholds are selected on other user folds and applied to the held fold
(cross-fitting on val labels; no training and no val labels used as features).
"""
import json
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import polars as pl
from loguru import logger

from ..core.config import Config
from ..core.frontmatter import set_frontmatter
from ..core.paths import REPO_ROOT, run_dir
from ..features.tabular import load_table
from ..metrics import ndcg_per_feed, ndcg_report, paired_bootstrap
from ..tracking.hypotheses import update as update_hypotheses
from .cv import user_folds
from .runner import git_state, prepare_run, _slices

START, END = "<!-- results:start -->", "<!-- results:end -->"


def _zscore(score: np.ndarray, feed: np.ndarray) -> np.ndarray:
    """Per-feed standardization so base/stage scores share a scale."""
    return pl.DataFrame({"feed_id": feed, "v": score}).with_columns(
        pl.when(pl.col("v").std(ddof=0).over("feed_id") > 0)
        .then((pl.col("v") - pl.col("v").mean().over("feed_id"))
              / pl.col("v").std(ddof=0).over("feed_id"))
        .otherwise(0.0).alias("z")
    )["z"].to_numpy()


def _feed_sizes(feed: np.ndarray) -> np.ndarray:
    if len(feed) == 0:
        return np.array([], dtype=np.int64)
    starts = np.r_[0, np.flatnonzero(feed[1:] != feed[:-1]) + 1]
    return np.diff(np.r_[starts, len(feed)])


def _slices_by_feed(feed: np.ndarray) -> list[np.ndarray]:
    """Row indices grouped by feed (feeds are consecutive in val)."""
    order = np.argsort(feed, kind="stable")
    f = feed[order]
    starts = np.r_[0, np.flatnonzero(f[1:] != f[:-1]) + 1]
    ends = np.r_[starts[1:], len(f)]
    return [order[s:e] for s, e in zip(starts, ends)]


def _top(score: np.ndarray, idx: np.ndarray, k: int) -> np.ndarray:
    return idx[np.argsort(-score[idx], kind="stable")[:k]]


def _apply(mode, base, stage, base_z, stage_z, expected_pos, large, feed, fold, target, grid, k):
    """Cross-fitted routing: best threshold on fit folds, applied to held fold."""
    out = base_z.copy()
    chosen = []
    groups = _slices_by_feed(feed)
    for f in range(int(fold.max()) + 1):
        fit, held = fold != f, fold == f
        best_t, best_v = grid[0], -np.inf
        for t in grid:
            cand = base_z.copy()
            if mode == "expected_pos":
                use = expected_pos < t
                cand[use] = stage_z[use]
            elif mode == "disagreement":
                for idx in groups:
                    top = _top(base, idx, k)
                    pick = top[np.abs(base_z[top] - stage_z[top]) > t]
                    cand[pick] = stage_z[pick]
            elif mode == "disagreement_large":
                for idx in groups:
                    if not large[idx[0]]:
                        continue
                    top = _top(base, idx, k)
                    pick = top[np.abs(base_z[top] - stage_z[top]) > t]
                    cand[pick] = stage_z[pick]
            else:
                raise ValueError(f"unknown posthoc mode {mode!r}")
            v = ndcg_report(feed[fit], cand[fit], target[fit])["ndcg"]
            if v > best_v:
                best_t, best_v = float(t), v
        # apply chosen threshold to the held fold
        cand = base_z.copy()
        if mode == "expected_pos":
            use = expected_pos < best_t
            cand[use] = stage_z[use]
        elif mode == "disagreement":
            for idx in groups:
                top = _top(base, idx, k)
                pick = top[np.abs(base_z[top] - stage_z[top]) > best_t]
                cand[pick] = stage_z[pick]
        else:  # disagreement_large
            for idx in groups:
                if not large[idx[0]]:
                    continue
                top = _top(base, idx, k)
                pick = top[np.abs(base_z[top] - stage_z[top]) > best_t]
                cand[pick] = stage_z[pick]
        out[held] = cand[held]
        chosen.append({"fold": f, "threshold": best_t, "fit_ndcg": round(best_v, 6)})
    return out, chosen


def train_posthoc_router(cfg: Config) -> dict:
    out, sink, seed = prepare_run(cfg)
    started = time.time()
    r = cfg.posthoc_router
    exp = cfg.experiment

    val = load_table("val", cfg.data)
    frame = val.frame.select("feed_id", "user_id", "item_id", "target")

    def _preds(run_id, alias):
        p = pl.read_parquet(run_dir(run_id) / "val_pred.parquet").select(
            "feed_id", "item_id", pl.col("score").alias(alias)
        )
        return frame.join(p, on=["feed_id", "item_id"], how="left", maintain_order="left")

    frame = _preds(r["base_run"], "base")
    frame = _preds(r["stage2_run"], "stage")
    if frame["base"].null_count() or frame["stage"].null_count():
        raise ValueError("base/stage predictions do not cover val")

    feed = frame["feed_id"].to_numpy()
    target = frame["target"].to_numpy()
    base_s = frame["base"].to_numpy()
    stage_s = frame["stage"].to_numpy()
    base_z = _zscore(base_s, feed)
    stage_z = _zscore(stage_s, feed)
    fold = user_folds(frame["user_id"].to_numpy(), int(r.get("folds", 5)), int(r.get("seed", 0)))
    sizes = _feed_sizes(feed)
    size_per_row = np.repeat(sizes, sizes)
    large = size_per_row > int(r.get("large_threshold", 100))

    # H-054 signal: sum of OOF P(y=1) per feed from the relevance model.
    expected_pos = np.zeros(len(feed), np.float64)
    if r.get("relevance_run"):
        p = pl.read_parquet(run_dir(r["relevance_run"]) / "val_pred.parquet").select(
            "feed_id", "item_id", pl.col("score").alias("p")
        )
        rel = frame.select("feed_id", "item_id").join(p, on=["feed_id", "item_id"], how="left", maintain_order="left")
        by_feed = rel.group_by("feed_id").agg(pl.col("p").sum().alias("expected_pos"))
        emap = dict(zip(by_feed["feed_id"].to_list(), by_feed["expected_pos"].to_list()))
        expected_pos = np.array([emap.get(int(f), 0.0) for f in feed], np.float64)

    grid = [float(x) for x in r.get("threshold_grid", [0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5])]
    k = int(r.get("topk", 30))
    modes = list(r.get("modes", ["disagreement", "disagreement_large", "expected_pos"]))
    if "expected_pos" in modes and not r.get("relevance_run"):
        modes.remove("expected_pos")

    base_report, stage_report = ndcg_report(feed, base_s, target), ndcg_report(feed, stage_s, target)
    mode_results = {}
    for mode in modes:
        score, choice = _apply(mode, base_s, stage_s, base_z, stage_z, expected_pos, large,
                               feed, fold, target, grid, k)
        mode_results[mode] = {
            "val": ndcg_report(feed, score, target),
            "vs_base": paired_bootstrap(feed, base_s, score, target, seed=seed),
            "vs_stage2": paired_bootstrap(feed, stage_s, score, target, seed=seed),
            "choice": choice,
        }

    primary = r.get("primary_mode", modes[0])
    if primary not in mode_results:
        raise ValueError(f"primary_mode {primary!r} is not in modes {modes}")
    primary_score = None
    # recompute primary score for slices/artifact
    for mode in modes:
        if mode == primary:
            primary_score, _ = _apply(mode, base_s, stage_s, base_z, stage_z, expected_pos, large,
                                      feed, fold, target, grid, k)
    pred_frame = frame.select("feed_id", "item_id").with_columns(pl.Series("score", primary_score))
    pred_frame.write_parquet(out / "val_pred.parquet")

    per_feed_f, per_feed_v = ndcg_per_feed(feed, primary_score, target)
    results = {
        "experiment": exp.id, "hypothesis": exp.get("hypothesis"),
        "started": datetime.now().isoformat(timespec="seconds"),
        "finished": datetime.now().isoformat(timespec="seconds"),
        "git": git_state(), "feature_version": cfg.data.feature_version,
        "train": {"rows": len(frame), "feeds": len(np.unique(feed)), "base_run": r["base_run"],
                  "stage2_run": r["stage2_run"], "modes": modes, "primary_mode": primary},
        "best_step": 0, "val": mode_results[primary]["val"],
        "slices": _slices(val.frame, per_feed_v, per_feed_f, primary_score),
        "train_time_sec": round(time.time() - started), "n_features": len(val.features),
        "base": base_report, "stage2": stage_report, "modes": mode_results,
    }
    base = exp.get("baseline")
    if base:
        bp = run_dir(base) / "val_pred.parquet"
        if bp.exists():
            bdf = pl.read_parquet(bp).rename({"score": "base"})
            j = frame.select("feed_id", "item_id", "target").join(bdf, on=["feed_id", "item_id"]) \
                     .join(pred_frame, on=["feed_id", "item_id"])
            results["vs_baseline"] = {"baseline": base, **paired_bootstrap(
                j["feed_id"].to_numpy(), j["base"].to_numpy(), j["score"].to_numpy(), j["target"].to_numpy())}

    (out / "posthoc_router.json").write_text(json.dumps(mode_results, indent=2, ensure_ascii=False) + "\n")
    readme = Path(cfg._path).parent / "README.md" if cfg.get("update_readme", True) else None
    (out / "results.json").write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n")
    if readme is not None:
        _write_readme(readme, results)
        update_hypotheses(REPO_ROOT)
    logger.info(f"RESULT {exp.id} primary={primary}: {results['val']}")
    logger.remove(sink)
    return results


def _write_readme(path: Path, results: dict) -> None:
    if not path.exists():
        return
    text = path.read_text()
    base, stage = results["base"], results["stage2"]
    lines = [
        f"_Обновлено автоматически: {results['finished']}, commit `{results['git']['commit'][:7]}`_",
        "",
        f"| Источник | NDCG | NDCG@10 | NDCG@30 |",
        "|---|---:|---:|---:|",
        f"| base (`{results['train']['base_run']}`) | **{base['ndcg']:.5f}** | {base['ndcg_at_10']:.5f} | {base['ndcg_at_30']:.5f} |",
        f"| stage2 (`{results['train']['stage2_run']}`) | **{stage['ndcg']:.5f}** | {stage['ndcg_at_10']:.5f} | {stage['ndcg_at_30']:.5f} |",
        "",
        "| Режим | NDCG | Δ base (95% CI) | Δ stage2 (95% CI) |",
        "|---|---:|---:|---:|",
    ]
    for mode, r in results["modes"].items():
        db, ds = r["vs_base"], r["vs_stage2"]
        lines.append(f"| {mode}{' (primary)' if mode == results['train']['primary_mode'] else ''} | "
                     f"**{r['val']['ndcg']:.5f}** | {db['delta']:+.5f} [{db['ci95'][0]:+.5f}, {db['ci95'][1]:+.5f}] | "
                     f"{ds['delta']:+.5f} [{ds['ci95'][0]:+.5f}, {ds['ci95'][1]:+.5f}] |")
    if "vs_baseline" in results:
        b = results["vs_baseline"]
        lines += ["", f"Δ к `{b['baseline']}`: {b['delta']:+.5f} [{b['ci95'][0]:+.5f}, {b['ci95'][1]:+.5f}]"]
    lines += ["", "Срезы val NDCG (primary):", ""]
    for name, groups in results["slices"].items():
        lines.append(f"- {name}: " + ", ".join(f"{k}: {v['ndcg']:.4f} ({v['feeds']})" for k, v in groups.items()))
    body = "\n".join(lines)
    if START in text and END in text:
        head, rest = text.split(START, 1)
        _, tail = rest.split(END, 1)
        text = f"{head}{START}\n{body}\n{END}{tail}"
    text = set_frontmatter(text, {
        "val_ndcg": results["val"]["ndcg"],
        "delta": results.get("vs_baseline", {}).get("delta"),
        "delta_ci95": results.get("vs_baseline", {}).get("ci95"),
    })
    path.write_text(text)
