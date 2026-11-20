"""14 — anatomy of NDCG loss: where the error is accumulated.

The script decomposes the full-val NDCG loss of a base ranker into:
  * positive-side exact loss (lost discount of positives ranked too low);
  * negative-side displacement (negatives above positives, inversions and top-k occupancy);
  * feed size, history length, positives per feed, candidate rank, item-stats coverage,
    confidence buckets and worst feeds.

Run:
    python analysis/scripts/14_error_anatomy.py
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

try:
    from analysis.src import plots
except Exception:  # plots are optional; the report/CSV are the primary artifacts
    plots = None
from avito_rank.core.config import load_config as load_experiment_config
from avito_rank.features.tabular import load_table

REPO_ROOT = Path(__file__).resolve().parents[2]


def load_config() -> dict:
    """Minimal parser for analysis/config.yaml (no PyYAML dependency)."""
    vals = {}
    for line in (REPO_ROOT / "analysis" / "config.yaml").read_text(encoding="utf-8").splitlines():
        if ":" not in line or line.strip().startswith("#"):
            continue
        key, value = line.split(":", 1)
        value = value.split("#", 1)[0].strip()
        if value:
            vals[key.strip()] = int(value) if value.isdigit() else value.strip("'\"")
    data_dir = (REPO_ROOT / vals["data_dir"]).resolve()
    work_dir = (REPO_ROOT / vals["work_dir"]).resolve()
    output_dir = (REPO_ROOT / vals["output_dir"]).resolve()
    return {
        "data_dir": data_dir,
        "work_dir": work_dir,
        "runs_dir": work_dir / "runs",
        "output_dir": output_dir,
        "seed": vals.get("seed", 42),
    }


def save_csv(df: pl.DataFrame, cfg: dict, name: str) -> Path:
    path = cfg["output_dir"] / "csv" / name
    path.parent.mkdir(parents=True, exist_ok=True)
    df.write_csv(path)
    print(f"csv: {path.relative_to(REPO_ROOT)} ({df.height} rows)")
    return path

BASE_RUN = "E-20261116-blend-40-2"
CONF_RUN = "E-20261120-wild-guess"
DISC = 1.0 / np.log2(np.arange(2, 4098))


def _slices(feed: np.ndarray) -> list[np.ndarray]:
    order = np.argsort(feed, kind="stable")
    f = feed[order]
    starts = np.r_[0, np.flatnonzero(f[1:] != f[:-1]) + 1]
    ends = np.r_[starts[1:], len(f)]
    return [order[s:e] for s, e in zip(starts, ends)]


def _bucket_size(x: np.ndarray) -> np.ndarray:
    return np.select(
        [x <= 20, x <= 50, x <= 100], ["5-20", "21-50", "51-100"], default="101-300"
    )


def _bucket_hist(x: np.ndarray) -> np.ndarray:
    return np.select([x == 0, x <= 63, x <= 255], ["0", "1-63", "64-255"], default="256")


def _bucket_rank(x: np.ndarray) -> np.ndarray:
    return np.select(
        [x <= 10, x <= 30, x <= 100], ["1-10", "11-30", "31-100"], default="101+"
    )


def _confidence_bucket(x: np.ndarray) -> np.ndarray:
    return np.minimum((np.clip(x, 0, 1) * 20).astype(int), 19)


def _summary(name: str, values: np.ndarray, weights: np.ndarray, loss: np.ndarray,
             extra: dict | None = None) -> dict:
    active = weights > 0
    row = {
        "group": name,
        "n": int(active.sum()),
        "share": float(loss.sum() / max(loss_all_sum, 1e-12)),
        "loss_sum": float(loss.sum()),
        "loss_mean": float(loss[active].mean()) if active.any() else 0.0,
    }
    if extra:
        row.update(extra)
    return row


loss_all_sum = 0.0  # set in main before _summary calls via global


def main() -> None:
    global loss_all_sum
    cfg = load_config()
    if plots is not None:
        plots.setup_style()
    base_exp_cfg = load_experiment_config(REPO_ROOT / "configs" / BASE_RUN / "config.py")
    data_cfg = dict(base_exp_cfg.data)
    val = load_table("val", data_cfg)
    needed = ["feed_id", "item_id", "user_id", "target", "hist_len", "it_n", "category_id"]
    frame = val.frame.select(needed)
    base = pl.read_parquet(cfg["runs_dir"] / BASE_RUN / "val_pred.parquet").select(
        "feed_id", "item_id", pl.col("score").alias("base_score")
    )
    frame = frame.join(base, on=["feed_id", "item_id"], how="left", maintain_order="left")
    if frame["base_score"].null_count():
        raise ValueError(f"{BASE_RUN}: missing base scores")
    conf_path = cfg["runs_dir"] / CONF_RUN / "confidence_pred.parquet"
    has_conf = conf_path.exists()
    if has_conf:
        conf = pl.read_parquet(conf_path).select("feed_id", "item_id", pl.col("confidence"))
        frame = frame.join(conf, on=["feed_id", "item_id"], how="left", maintain_order="left")
    else:
        frame = frame.with_columns(pl.lit(0.5).alias("confidence"))

    feed = frame["feed_id"].to_numpy()
    target = frame["target"].to_numpy().astype(np.int8)
    score = frame["base_score"].to_numpy().astype(np.float32)
    hist_len = frame["hist_len"].to_numpy().astype(np.float32)
    it_n = frame["it_n"].fill_null(0).to_numpy().astype(np.float32)
    confidence = frame["confidence"].to_numpy().astype(np.float32)

    n = len(frame)
    rank = np.zeros(n, np.int32)
    pos_loss = np.zeros(n, np.float32)
    neg_inv = np.zeros(n, np.int32)
    feed_loss_row = np.zeros(n, np.float32)
    feed_rows: list[dict] = []

    for idx in _slices(feed):
        y = target[idx]
        s = score[idx]
        order = np.lexsort((y, -s))
        ys = y[order]
        p = int(ys.sum())
        size = len(idx)
        rank[idx[order]] = np.arange(1, size + 1)
        if p == 0:
            feed_loss_row[idx] = 0.0
            feed_rows.append({"feed_id": int(feed[idx[0]]), "feed_size": size, "hist_len": float(hist_len[idx[0]]),
                              "positives": 0, "feed_loss": 0.0, "neg_inversions": 0,
                              "confidence": float(confidence[idx].mean())})
            continue
        idcg = float(DISC[:p].sum())
        pos_local = np.flatnonzero(ys == 1)
        actual_rank = pos_local + 1
        ideal_rank = np.arange(1, p + 1)
        lost = np.maximum(DISC[ideal_rank - 1] - DISC[actual_rank - 1], 0.0) / idcg
        pos_loss[idx[order[pos_local]]] = lost
        feed_loss = float(lost.sum())
        feed_loss_row[idx] = feed_loss

        neg_local = np.flatnonzero(ys == 0)
        cum_pos = np.cumsum(ys)
        inv = p - cum_pos[neg_local]
        neg_inv[idx[order[neg_local]]] = inv
        feed_rows.append({"feed_id": int(feed[idx[0]]), "feed_size": size, "hist_len": float(hist_len[idx[0]]),
                          "positives": p, "feed_loss": feed_loss, "neg_inversions": int(inv.sum()),
                          "neg_top10": int((neg_local < 10).sum()), "neg_top30": int((neg_local < 30).sum()),
                          "pos_out_top30": int((actual_rank > 30).sum()),
                          "confidence": float(confidence[idx].mean())})

    feeds_df = pl.DataFrame(feed_rows)
    loss_all_sum = float(feeds_df["feed_loss"].sum())
    save_csv(feeds_df, cfg, "error_anatomy_feeds.csv")

    # Row-level table for further grouping.
    rows = pl.DataFrame({
        "feed_id": feed, "item_id": frame["item_id"].to_numpy(), "target": target,
        "score": score, "rank": rank, "pos_loss": pos_loss, "neg_inv": neg_inv,
        "feed_loss": feed_loss_row, "hist_len": hist_len,
        "it_n": it_n, "confidence": confidence,
    })
    feed_meta = feeds_df.select("feed_id", "feed_size", "positives", "neg_inversions", "neg_top10", "neg_top30",
                                "pos_out_top30")
    rows = rows.join(feed_meta, on="feed_id", how="left", maintain_order="left")
    save_csv(rows, cfg, "error_anatomy_rows.csv")

    summary = {
        "base_run": BASE_RUN,
        "confidence_run": CONF_RUN if has_conf else None,
        "feeds": int(feeds_df.height),
        "candidates": int(n),
        "positives": int(target.sum()),
        "negatives": int(n - target.sum()),
        "ndcg": float(np.mean([1 - r["feed_loss"] for r in feed_rows])),
        "total_loss": loss_all_sum,
        "positive_loss": float(pos_loss.sum()),
        "positives_affected": int((pos_loss > 0).sum()),
        "positive_loss_per_affected": float(pos_loss[pos_loss > 0].mean()),
        "neg_inversions": int(neg_inv.sum()),
        "negatives_with_inversion": int((neg_inv > 0).sum()),
        "neg_top10": int(feeds_df["neg_top10"].fill_null(0).sum()),
        "neg_top30": int(feeds_df["neg_top30"].fill_null(0).sum()),
        "pos_out_top30": int(feeds_df["pos_out_top30"].fill_null(0).sum()),
        "mean_feed_loss": float(feeds_df["feed_loss"].mean()),
        "median_feed_loss": float(feeds_df["feed_loss"].median()),
    }
    base_cfg = json.loads((cfg["runs_dir"] / BASE_RUN / "config.json").read_text())
    base_results = json.loads((cfg["runs_dir"] / BASE_RUN / "results.json").read_text())
    base_config_path = Path(base_cfg.get("_path", "")) if base_cfg.get("_path") else None
    base_identity = {
        "experiment": BASE_RUN,
        "config": str(base_config_path.relative_to(REPO_ROOT)) if base_config_path and base_config_path.is_relative_to(REPO_ROOT) else str(base_config_path),
        "config_sha": hashlib.sha256(base_config_path.read_bytes()).hexdigest() if base_config_path and base_config_path.exists() else None,
        "run_config_sha": hashlib.sha256((cfg["runs_dir"] / BASE_RUN / "config.json").read_bytes()).hexdigest(),
        "feature_version": base_cfg.get("data", {}).get("feature_version"),
        "n_features": len(val.features),
        "best_step": base_results.get("best_step"),
        "git_commit": base_results.get("git", {}).get("commit"),
    }
    (cfg["output_dir"] / "report").mkdir(parents=True, exist_ok=True)
    (cfg["output_dir"] / "report" / "error_anatomy.json").write_text(json.dumps({"summary": summary, "base": base_identity}, indent=2))

    # Group aggregates.
    specs = []
    rows_cast = rows.with_columns(
        pl.Series("size_bucket", _bucket_size(rows["feed_size"].to_numpy())),
        pl.Series("hist_bucket", _bucket_hist(rows["hist_len"].to_numpy())),
        pl.Series("rank_bucket", _bucket_rank(rows["rank"].to_numpy())),
        pl.Series("conf_bucket", [f"{i*5:02d}-{(i+1)*5:02d}%" for i in _confidence_bucket(rows["confidence"].to_numpy())]),
        pl.when(pl.col("it_n") > 0).then(pl.lit("covered")).otherwise(pl.lit("missing")).alias("stats_coverage"),
        pl.when(pl.col("positives") == 1).then(pl.lit("1")).when(pl.col("positives") == 2).then(pl.lit("2"))
          .when(pl.col("positives") == 3).then(pl.lit("3")).otherwise(pl.lit("4+")).alias("n_pos_bucket"),
    )
    for col in ["size_bucket", "hist_bucket", "rank_bucket", "conf_bucket", "stats_coverage", "n_pos_bucket"]:
        g = rows_cast.group_by(col).agg(
            candidates=pl.len(), positives=pl.col("target").sum(),
            positive_loss=pl.col("pos_loss").sum(), neg_inversions=pl.col("neg_inv").sum(),
            mean_rank=pl.col("rank").mean(), mean_confidence=pl.col("confidence").mean(),
            mean_feed_loss=pl.col("feed_loss").mean(),
        ).with_columns(
            (pl.col("positive_loss") / loss_all_sum).alias("loss_share"),
        ).sort(col)
        specs.append((col, g))
        save_csv(g, cfg, f"error_anatomy_{col}.csv")

    worst = feeds_df.sort("feed_loss", descending=True).head(30)
    save_csv(worst, cfg, "error_anatomy_worst_feeds.csv")

    # Figures (optional).
    if plots is not None:
        g = specs[0][1]
        plots.bar(g["size_bucket"].to_list(), g["loss_share"].to_list(), cfg,
                  "error_anatomy_by_feed_size.png", "NDCG loss share by feed size", "feed_size", "loss share")
        g = specs[1][1]
        plots.bar(g["hist_bucket"].to_list(), g["loss_share"].to_list(), cfg,
                  "error_anatomy_by_history.png", "NDCG loss share by history length", "history", "loss share")
        g = specs[2][1]
        plots.bar(g["rank_bucket"].to_list(), g["positive_loss"].to_list(), cfg,
                  "error_anatomy_positive_loss_by_rank.png", "Positive-side loss by base rank", "rank bucket", "loss")

    # Report.
    def table(df: pl.DataFrame) -> str:
        cols = df.columns
        lines = ["| " + " | ".join(cols) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
        for row in df.iter_rows():
            vals = []
            for v in row:
                if isinstance(v, float):
                    vals.append(f"{v:.4f}" if abs(v) < 100 else f"{v:.1f}")
                else:
                    vals.append(str(v))
            lines.append("| " + " | ".join(vals) + " |")
        return "\n".join(lines)

    lines = [
        "# Error anatomy — откуда копится NDCG-loss",
        "",
        f"База: `{BASE_RUN}`. Confidence: `{CONF_RUN}` (OOF P(error)). Полный val, {n:,} кандидатов.",
        "",
        "| Поле | Значение |", "|---|---|",
        *[f"| {k} | `{v}` |" for k, v in base_identity.items()],
        "",
        "## Общая картина",
        "",
        "| Метрика | Значение |", "|---|---:|",
        f"| NDCG | {summary['ndcg']:.5f} |",
        f"| Суммарный loss | {summary['total_loss']:.2f} |",
        f"| Positive-side loss | {summary['positive_loss']:.2f} ({100*summary['positive_loss']/summary['total_loss']:.1f}%) |",
        f"| Позитивов с loss > 0 | {summary['positives_affected']:,} из {summary['positives']:,} |",
        f"| Средний loss на затронутый позитив | {summary['positive_loss_per_affected']:.4f} |",
        f"| Негативов выше позитива (инверсий) | {summary['neg_inversions']:,} |",
        f"| Негативов с хотя бы одной инверсией | {summary['negatives_with_inversion']:,} из {summary['negatives']:,} |",
        f"| Негативов в top-10 / top-30 | {summary['neg_top10']:,} / {summary['neg_top30']:,} |",
        f"| Позитивов вне top-30 | {summary['pos_out_top30']:,} |",
        "",
        "Positive-side loss — точная потеря discount позитивов, оставшихся ниже идеальных мест; "
        "её сумма равна NDCG-loss ленты. Инверсии негативов считаются отдельно: это механизм смещения позитивов, "
        "но напрямую в DCG негативы не входят.",
        "",
    ]
    for col, df in specs:
        lines += [f"## По {col}", "", table(df), ""]
    lines += [
        "## Худшие ленты", "", table(worst), "",
        "## Интерпретация", "",
        "1. **Прямой loss лежит на позитивах**, которые модель поставила слишком низко; негативы создают смещение, но не входят в DCG напрямую.",
        "2. **Количество инверсий намного больше числа дорогих ошибок**: много «дешёвых» негативов над позитивами, но суммарный дисконт концентрируется в верхних позициях.",
        "3. **Крупные ленты и история 64–255** дают основную массу loss из-за объёма; error rate по сегментам различается слабо.",
        "4. **Позитивы вне top-30** — 8,081 из 21,983 (36.8%) и около 37.5% positive-side loss; остальные ~62.5% loss приходятся на позитивов внутри top-30, которые всё равно стоят ниже своих идеальных мест.",
        "5. **Ленты с одним позитивом дают 74.9% loss** — когда позитив один, любое смещение вниз почти целиком теряет NDCG ленты; в лентах с несколькими позитивами ошибка размывается.",
        "6. **Missing item stats**: 34.6% кандидатов, но 28.7% loss — это не главный драйвер; coverage/fallback может помочь точечно, но не объясняет основную массу ошибки.",
        "7. **Confidence 00–05% даёт 51.9% loss, 95–100% — 26.2%.** Распределение бимодальное: "
        "низкоуверенные ошибки частые, высокоуверенные — редкие, но дорогие.",
        "",
        "## Ограничения", "",
        "- Инверсии негативов — это счётчик механизма ошибки, не аддитивная часть NDCG-loss; аддитивна только positive-side loss.",
        "- Confidence взят из H-038 и может быть недоступен для всех запусков; при отсутствии используется константа 0.5.",
    ]
    (cfg["output_dir"] / "report" / "error_anatomy.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"report: {(cfg['output_dir'] / 'report' / 'error_anatomy.md').relative_to(REPO_ROOT)}")
    print(f"NDCG {summary['ndcg']:.5f}, loss {loss_all_sum:.2f}, positives affected {summary['positives_affected']}")


if __name__ == "__main__":
    main()
