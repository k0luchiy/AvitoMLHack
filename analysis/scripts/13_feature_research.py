"""13 — full feature research across all finished runs with feature importance.

The script combines:
  * per-run feature importance (normalized gain), config identity and metadata;
  * stability across comparable run groups (ranking full 127, hist-v1, ablations,
    stage2, binary relevance, added features);
  * existing feature summary / missingness / correlations / VIF / drift tables;
  * a config-specific report with concrete recommendations.

Run:
    python analysis/scripts/13_feature_research.py
"""
from __future__ import annotations

import hashlib
import json
import re
import sys
from pathlib import Path

import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from analysis.src import plots
from analysis.src.common import REPO_ROOT, load_config, save_csv


def feature_family(name: str) -> str:
    if name == "cat_frac":
        return "category"
    if name.endswith("_frac"):
        return "count_ratio"
    if name.endswith(("_rk", "_dm")) or name == "feed_size":
        return "in_feed_context"
    if name.startswith("it_"):
        return "item_stats"
    if name.startswith("cf_"):
        return "covis"
    if name in {"category_id", "cat_share_feed"} or name.startswith("cat_"):
        return "category"
    if name.startswith("h_") or name == "hist_len":
        return "history"
    if name in {"dot", "cos", "item_norm", "user_norm", "emb_missing"}:
        return "user_item"
    if name.startswith("cc_") or name == "cos_feed_centroid":
        return "candidate_set"
    if name.startswith("u_") or name.startswith("s1_"):
        return "history_extra"
    if name.startswith("pca_"):
        return "pca"
    if re.fullmatch(r"f[1-5]", name):
        return "base_f"
    return "other"


def _sha(path: Path | None) -> str | None:
    if path is None or not path.exists():
        return None
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _relative(path: Path | None) -> str | None:
    if path is None:
        return None
    try:
        return str(path.relative_to(REPO_ROOT))
    except ValueError:
        return str(path)


def load_run(cfg: dict, run_dir: Path) -> dict:
    fi_path = run_dir / "feature_importance.json"
    results_path = run_dir / "results.json"
    config_path = run_dir / "config.json"
    if not (fi_path.exists() and results_path.exists() and config_path.exists()):
        return None
    results = json.loads(results_path.read_text())
    config = json.loads(config_path.read_text())
    raw = json.loads(fi_path.read_text())
    if isinstance(raw, dict):
        rows = [{"feature": k, "gain": float(v)} for k, v in raw.items()]
    else:
        rows = [{"feature": r["feature"], "gain": float(r.get("gain", r.get("importance", 0)))} for r in raw]
    frame = pl.DataFrame(rows)
    if frame.height == 0 or frame["gain"].sum() <= 0:
        return None
    frame = frame.with_columns(
        (pl.col("gain") / pl.col("gain").sum()).alias("share"),
        pl.col("feature").map_elements(feature_family, return_dtype=pl.String).alias("family"),
    ).with_columns(pl.col("share").cum_sum().alias("cumulative")).sort("gain", descending=True).with_row_index("rank", offset=1)
    data = config.get("data", {})
    model_params = config.get("model", {}).get("params", {})
    experiment = config.get("experiment", {})
    meta = {
        "experiment": run_dir.name,
        "hypothesis": experiment.get("hypothesis"),
        "owner": experiment.get("owner"),
        "config": _relative(Path(config["_path"]) if config.get("_path") else None),
        "config_sha": _sha(Path(config["_path"]) if config.get("_path") else None),
        "run_config_sha": _sha(config_path),
        "feature_version": data.get("feature_version"),
        "n_features": results.get("n_features") or frame.height,
        "objective": model_params.get("objective", "lambdarank"),
        "cv": bool(config.get("cv")),
        "item_stats": bool(data.get("item_stats")),
        "feed_weight": data.get("feed_weight"),
        "neg_per_feed": data.get("neg_per_feed"),
        "train_files": data.get("train_files"),
        "val_ndcg": results.get("val", {}).get("ndcg"),
        "best_step": results.get("best_step"),
        "git_commit": results.get("git", {}).get("commit"),
    }
    return {"meta": meta, "frame": frame}


def assign_group(meta: dict) -> str:
    if meta["objective"] == "binary":
        return "binary_relevance"
    if meta["cv"]:
        return "stage2"
    if meta["n_features"] == 113:
        return "hist_v1_113"
    if meta["n_features"] > 127:
        return "added_features"
    if meta["n_features"] < 127:
        return "drop_ablations"
    return "ranking_full_127"


def aggregate_group(runs: list[dict]) -> tuple[pl.DataFrame, pl.DataFrame]:
    frames = []
    for r in runs:
        f = r["frame"].select("feature", "share", "rank", "family")
        frames.append(f.with_columns(pl.lit(r["meta"]["experiment"]).alias("run")))
    all_fi = pl.concat(frames, how="diagonal_relaxed")
    features = sorted(all_fi["feature"].unique().to_list())
    n_runs = len(runs)
    rows = []
    for feat in features:
        part = all_fi.filter(pl.col("feature") == feat)
        shares = part["share"].to_numpy()
        ranks = part["rank"].to_numpy()
        rows.append({
            "feature": feat,
            "family": part["family"][0],
            "runs_present": len(part),
            "mean_share": float(shares.sum() / n_runs),
            "mean_rank_present": float(ranks.mean()),
            "top20_freq": float(((ranks <= 20).sum()) / n_runs),
            "max_share": float(shares.max()),
        })
    feature_table = pl.DataFrame(rows).sort("mean_share", descending=True)
    fam = feature_table.group_by("family").agg(
        features=pl.len(), mean_share=pl.col("mean_share").sum(),
        top_feature=pl.col("feature").first(), top_share=pl.col("mean_share").first(),
    ).sort("mean_share", descending=True)
    return feature_table, fam


def md_table(df: pl.DataFrame, limit: int | None = None) -> str:
    if limit:
        df = df.head(limit)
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


def main() -> None:
    plots.setup_style()
    cfg = load_config()
    runs = []
    for run_dir in sorted(cfg["runs_dir"].iterdir()):
        if not run_dir.is_dir() or run_dir.name.endswith("__smoke"):
            continue
        r = load_run(cfg, run_dir)
        if r:
            runs.append(r)
    if not runs:
        raise SystemExit("no runs with feature_importance.json")
    run_rows = [{**r["meta"], "group": assign_group(r["meta"])} for r in runs]
    runs_df = pl.DataFrame(run_rows)
    save_csv(runs_df, cfg, "feature_research_runs.csv")

    groups: dict[str, list[dict]] = {}
    for r in runs:
        groups.setdefault(assign_group(r["meta"]), []).append(r)

    agg_rows = []
    group_features: dict[str, pl.DataFrame] = {}
    group_families: dict[str, pl.DataFrame] = {}
    for group, items in groups.items():
        feature_table, fam = aggregate_group(items)
        group_features[group] = feature_table
        group_families[group] = fam
        save_csv(feature_table.with_columns(pl.lit(group).alias("group")), cfg, f"feature_research_{group}_features.csv")
        save_csv(fam.with_columns(pl.lit(group).alias("group")), cfg, f"feature_research_{group}_families.csv")
        for row in feature_table.head(20).iter_rows(named=True):
            agg_rows.append({"group": group, **row})
    top_features_df = pl.DataFrame(agg_rows)
    save_csv(top_features_df, cfg, "feature_research_top_features.csv")

    # Existing feature-quality tables.
    csv_dir = cfg["output_dir"] / "csv"
    feature_summary = pl.read_csv(csv_dir / "feature_summary.csv") if (csv_dir / "feature_summary.csv").exists() else pl.DataFrame()
    corr = pl.read_csv(csv_dir / "corr_top_pairs.csv") if (csv_dir / "corr_top_pairs.csv").exists() else pl.DataFrame()
    vif = pl.read_csv(csv_dir / "vif.csv") if (csv_dir / "vif.csv").exists() else pl.DataFrame()
    shift = pl.read_csv(csv_dir / "shift_ks.csv") if (csv_dir / "shift_ks.csv").exists() else pl.DataFrame()

    # Figures for the main comparable group.
    main = group_features.get("ranking_full_127")
    if main is not None:
        top = main.head(20)
        plots.bar(
            [f"{r['feature']} ({r['family'][:4]})" for r in top.iter_rows(named=True)],
            [r["mean_share"] for r in top.iter_rows(named=True)],
            cfg, "feature_research_top20.png", "Mean gain share across full-127 ranking runs",
            "feature", "share", horizontal=True, figsize=(10, 8), color=plots.PALETTE[0],
        )
    family_series = {g: dict(zip(f["family"].to_list(), f["mean_share"].to_list()))
                     for g, f in group_families.items()}
    families = sorted({fam for vals in family_series.values() for fam in vals},
                      key=lambda k: -sum(v.get(k, 0) for v in family_series.values()))
    plots.grouped_bar(
        families, {g: [family_series[g].get(f, 0) for f in families] for g in family_series},
        cfg, "feature_research_families.png", "Gain share by feature family across run groups",
        "family", "share", figsize=(11, 5),
    )

    # Report.
    report_dir = cfg["output_dir"] / "report"
    report_dir.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Feature research — все запуски с feature_importance",
        "",
        "> Отчёт собран из `$AVITO_WORK_DIR/runs/*`. Для каждого запуска записаны config, SHA-256, feature version, "
        "objective, val NDCG. Разные группы запусков не смешиваются: feature importance зависит от конфига и лосса.",
        "",
        "## Запуски и группы",
        "",
        md_table(runs_df.select("experiment", "group", "hypothesis", "feature_version", "n_features",
                                "objective", "val_ndcg", "config", "config_sha"), limit=40),
        "",
        "## Стабильные важные признаки по группам",
        "",
    ]
    for group in sorted(groups):
        lines += [f"### {group} ({len(groups[group])} runs)", "",
                  md_table(group_features[group].select("feature", "family", "mean_share", "mean_rank_present",
                                                        "top20_freq", "runs_present"), limit=20), ""]
    if main is not None:
        lines += ["## Группы признаков: ranking_full_127", "",
                  md_table(group_families["ranking_full_127"]), ""]
    if not feature_summary.is_empty():
        lines += ["## Качество признаков", "",
                  "Наибольшая доля NaN/240+ в train/val:", "",
                  md_table(feature_summary.filter((pl.col("nan_share") > 0.05) | (pl.col("null_share") > 0.05))
                           .select("split", "feature", "null_share", "nan_share", "mean", "p50", "p99")
                           .sort("nan_share", descending=True), limit=25), ""]
    if not corr.is_empty():
        lines += ["## Избыточность (топ корреляций)", "",
                  md_table(corr.sort("abs_pearson", descending=True).head(20)), ""]
    if not vif.is_empty():
        lines += ["## VIF (топ)", "", md_table(vif.sort("vif", descending=True).head(15)), ""]
    if not shift.is_empty():
        lines += ["## Train→val shift (топ KS)", "",
                  md_table(shift.sort("ks_train_val", descending=True).head(15)
                           .select("feature", "ks_train_val", "ks_val_test", "psi_train_val", "psi_val_test",
                                   "mean_train", "mean_val")), ""]
    lines += [
        "## Что делать с фичами",
        "",
        "1. **Не выкидывать фичи по одиночной важности.** H-029…H-032 и H-004 показали, что удаление ухудшает: "
        "деревья используют слабые/скореллированные признаки через взаимодействия.",
        "2. **Добавлять только новые версии признаков.** Новый блок/колонки меняют кэш; имя версии обязательно.",
        "3. **Главный сигнал — контекст и группа признаков `category`/`history`.** Это видно по mean gain share; "
        "удаление `category_id` стоит −0.0031.",
        "4. **item stats полезны, но покрытие неполное** (65% val, ~54% test). Стоит добавить индикаторы покрытия и "
        "fallback по категории/эмбеддинговым соседям; H-033/H-035 показали, что «чинить» длину истории напрямую не надо.",
        "5. **Избыточность терпима.** `cos≈dot`, `cat_cnt*` линейно зависимы, `h_centroid_rk≈h_mean_rk`; для деревьев это не ошибка, "
        "для линейных/NN моделей — нужна обработка.",
        "6. **Covis — самый сильный новый блок (H-023).** Следующий шаг — H-028 (нормировка на популярность) и полный 170-шардовый запуск.",
        "7. **Сильные сдвиги train→val**: `h_cnt_t1`, `cc_mean`, `dot/cos`, `h_max32`. Это зона риска; "
        "причины — другой состав кандидатов в val/test, а не просто shuffle.",
        "8. **Сегменты важнее глобальных весов**: крупные ленты дают 42.7% loss, история 64–255 — 57.5%; H-034/H-048/H-036 "
        "показали, что глобальные веса/negative budget не работают; нужны таргетированные признаки/модели.",
        "9. **Смотреть importance только вместе с конфигом.** В отчёте есть SHA конфигов и валидационная метрика запуска.",
        "",
        "## Ограничения",
        "",
        "- Feature importance — gain в конкретной модели; это не причинный эффект и не гарантия прироста при добавлении/удалении.",
        "- Разные objective (lambdarank, binary) и разные версии признаков разнесены по группам.",
        "- Таблицы качества/сдвига/корреляций взяты из предыдущих analysis-скриптов; они привязаны к их конфигу (см. `analysis/config.yaml`).",
    ]
    (report_dir / "feature_research.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"report: {(report_dir / 'feature_research.md').relative_to(REPO_ROOT)}")
    print(f"runs: {len(runs)}, groups: {len(groups)}")


if __name__ == "__main__":
    main()
