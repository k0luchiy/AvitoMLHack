"""12 — config-specific feature-importance reports.

Each report is tied to one finished run directory: the experiment id, the exact config
path, SHA-256 of config.py and of the run's config.json, feature version and git state
are written into the report. Feature importance changes when the config/features change,
so a report without that identity is not reusable.

    python analysis/scripts/12_feature_importance.py E-20261116-lgb-item-stats-40
    python analysis/scripts/12_feature_importance.py E-... E-... --top 30
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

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
    if name == "category_id" or name == "cat_share_feed" or name.startswith("cat_"):
        return "category"
    if name.startswith("h_") or name == "hist_len":
        return "history"
    if name in {"dot", "cos", "item_norm", "user_norm", "emb_missing"}:
        return "user_item"
    if name.startswith("cc_") or name == "cos_feed_centroid":
        return "candidate_set"
    if name.startswith("u_") or name.startswith("s1_"):
        return "history_extra"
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


def load_run(cfg: dict, experiment: str) -> dict:
    run_dir = cfg["runs_dir"] / experiment
    required = ["config.json", "results.json", "feature_importance.json"]
    missing = [name for name in required if not (run_dir / name).exists()]
    if missing:
        raise FileNotFoundError(f"{run_dir}: missing {', '.join(missing)}")

    config = json.loads((run_dir / "config.json").read_text())
    results = json.loads((run_dir / "results.json").read_text())
    raw = json.loads((run_dir / "feature_importance.json").read_text())
    if isinstance(raw, dict):
        rows = [{"feature": name, "gain": float(value)} for name, value in raw.items()]
    else:
        rows = [{"feature": row["feature"], "gain": float(row.get("gain", row.get("importance", 0)))}
                for row in raw]
    frame = pl.DataFrame(rows)
    if frame.height == 0 or frame["gain"].sum() <= 0:
        raise ValueError(f"{run_dir}: feature importance is empty or all zero")
    frame = frame.with_columns(
        (pl.col("gain") / pl.col("gain").sum()).alias("share"),
    ).with_columns(
        pl.col("share").cum_sum().alias("cumulative"),
    ).with_columns(
        pl.col("feature").map_elements(feature_family, return_dtype=pl.String).alias("family"),
    ).sort("gain", descending=True)

    config_path = Path(config["_path"]) if config.get("_path") else None
    data = config.get("data", {})
    git = results.get("git", {})
    meta = {
        "experiment": experiment,
        "hypothesis": config.get("experiment", {}).get("hypothesis"),
        "owner": config.get("experiment", {}).get("owner"),
        "config_path": _relative(config_path),
        "config_sha256": _sha(config_path),
        "run_config_sha256": _sha(run_dir / "config.json"),
        "feature_version": data.get("feature_version"),
        "extra_feature_versions": data.get("extra_feature_versions") or [],
        "train_files": data.get("train_files"),
        "train_from": data.get("train_from"),
        "item_stats": data.get("item_stats"),
        "count_ratios": data.get("count_ratios"),
        "feed_weight": data.get("feed_weight"),
        "neg_per_feed": data.get("neg_per_feed"),
        "cv": bool(config.get("cv")),
        "model": config.get("model", {}).get("type"),
        "num_boost_round": config.get("model", {}).get("num_boost_round"),
        "best_step": results.get("best_step"),
        "n_features": results.get("n_features"),
        "val_ndcg": results.get("val", {}).get("ndcg"),
        "train_rows": results.get("train", {}).get("rows"),
        "train_feeds": results.get("train", {}).get("feeds"),
        "git_commit": git.get("commit"),
        "git_branch": git.get("branch"),
        "git_dirty": git.get("dirty"),
    }
    return {"meta": meta, "frame": frame, "run_dir": run_dir}


def family_table(frame: pl.DataFrame) -> pl.DataFrame:
    rows = []
    for _, part in frame.group_by("family"):
        family = part["family"][0]
        top = part.sort("gain", descending=True).row(0, named=True)
        rows.append({
            "family": family,
            "features": part.height,
            "gain": float(part["gain"].sum()),
            "share": float(part["share"].sum()),
            "top_feature": top["feature"],
            "top_feature_share": float(top["share"]),
        })
    return pl.DataFrame(rows).sort("gain", descending=True)


def cumulative_needed(frame: pl.DataFrame, threshold: float) -> int:
    cumulative = frame["cumulative"].to_numpy()
    hit = int((cumulative >= threshold).argmax()) + 1
    return min(hit if cumulative.max() >= threshold else frame.height, frame.height)


def _fmt_pct(value: float) -> str:
    return f"{100 * value:.2f}%"


def _meta_table(meta: dict) -> str:
    fields = [
        ("experiment", "experiment"),
        ("hypothesis", "hypothesis"),
        ("owner", "owner"),
        ("config", "config_path"),
        ("config.py sha256", "config_sha256"),
        ("run config.json sha256", "run_config_sha256"),
        ("feature version", "feature_version"),
        ("extra feature versions", "extra_feature_versions"),
        ("train files", "train_files"),
        ("train from", "train_from"),
        ("item stats", "item_stats"),
        ("count ratios", "count_ratios"),
        ("feed weight", "feed_weight"),
        ("neg per feed", "neg_per_feed"),
        ("cv", "cv"),
        ("model", "model"),
        ("num boost round", "num_boost_round"),
        ("best step", "best_step"),
        ("n features", "n_features"),
        ("val NDCG", "val_ndcg"),
        ("train rows", "train_rows"),
        ("train feeds", "train_feeds"),
        ("git commit", "git_commit"),
        ("git branch", "git_branch"),
        ("git dirty", "git_dirty"),
    ]
    lines = ["| Поле | Значение |", "|---|---|"]
    for label, key in fields:
        value = meta.get(key)
        if key in {"config_sha256", "run_config_sha256"} and value:
            value = value[:16] + "…"
        lines.append(f"| {label} | `{value}` |")
    return "\n".join(lines)


def write_report(cfg: dict, report: dict, top_n: int) -> Path:
    meta, frame = report["meta"], report["frame"]
    exp = meta["experiment"]
    report_dir = cfg["output_dir"] / "report"
    report_dir.mkdir(parents=True, exist_ok=True)

    feature_csv = frame.select("feature", "family", "gain", "share", "cumulative")
    save_csv(feature_csv, cfg, f"feature_importance_{exp}.csv")
    families = family_table(frame)
    save_csv(families, cfg, f"feature_importance_families_{exp}.csv")

    top = frame.head(top_n)
    top_lines = ["| # | feature | family | gain | share | cumulative |", "|---:|---|---|---:|---:|---:|"]
    for index, row in enumerate(top.iter_rows(named=True), 1):
        top_lines.append(
            f"| {index} | `{row['feature']}` | {row['family']} | {row['gain']:.1f} | "
            f"{_fmt_pct(row['share'])} | {_fmt_pct(row['cumulative'])} |"
        )

    family_lines = ["| family | features | gain share | top feature | top share |", "|---|---:|---:|---|---:|"]
    for row in families.iter_rows(named=True):
        family_lines.append(
            f"| {row['family']} | {row['features']} | {_fmt_pct(row['share'])} | "
            f"`{row['top_feature']}` | {_fmt_pct(row['top_feature_share'])} |"
        )

    zero = frame.filter(pl.col("gain") <= 0)["feature"].to_list()
    concentration = "\n".join(
        f"- top-{k}: **{_fmt_pct(float(frame.head(k)['share'].sum()))}**"
        for k in (1, 5, 10, 20, 50)
        if frame.height >= k
    )
    thresholds = "\n".join(
        f"- {int(threshold * 100)}% gain: **{cumulative_needed(frame, threshold)}** features"
        for threshold in (0.5, 0.8, 0.9)
    )

    text = f"""# Feature importance — `{exp}`

> **Отчёт привязан к конкретному запуску и конфигу.** Feature importance меняется при
> изменении конфига, версии признаков, сэмплинга или модели. Не переносить выводы на
> другой `E-*` без перегенерации отчёта.

## Идентификация запуска

{_meta_table(meta)}

## Топ-{top_n} признаков по gain

{chr(10).join(top_lines)}

## Группы признаков

{chr(10).join(family_lines)}

## Концентрация важности

{concentration}

{thresholds}

- Признаков с нулевым gain: **{len(zero)}** из {frame.height}.
"""

    if zero:
        text += "\nНулевые: " + ", ".join(f"`{name}`" for name in zero[:40])
        if len(zero) > 40:
            text += f" … ещё {len(zero) - 40}"
        text += "\n"

    path = report_dir / f"feature_importance_{exp}.md"
    path.write_text(text, encoding="utf-8")
    print(f"report: {path.relative_to(REPO_ROOT)}")
    return path


def write_comparison(cfg: dict, reports: list[dict], top_n: int) -> Path:
    report_dir = cfg["output_dir"] / "report"
    report_dir.mkdir(parents=True, exist_ok=True)

    meta_lines = ["| experiment | hypothesis | config | feature version | n features | val NDCG | best step |",
                  "|---|---|---|---|---:|---:|---:|"]
    for report in reports:
        m = report["meta"]
        meta_lines.append(
            f"| `{m['experiment']}` | {m['hypothesis']} | `{m['config_path']}` | "
            f"`{m['feature_version']}` | {m['n_features']} | {m['val_ndcg']:.5f} | {m['best_step']} |"
        )

    sections = []
    for report in reports:
        m, frame = report["meta"], report["frame"]
        lines = [f"### `{m['experiment']}` — {m['hypothesis']}", "",
                 f"Конфиг: `{m['config_path']}`; sha256 `{(m['config_sha256'] or '')[:16]}`; "
                 f"features `{m['feature_version']}`; val NDCG `{m['val_ndcg']:.5f}`.", "",
                 "| # | feature | family | share |", "|---:|---|---|---:|"]
        for index, row in enumerate(frame.head(top_n).iter_rows(named=True), 1):
            lines.append(f"| {index} | `{row['feature']}` | {row['family']} | {_fmt_pct(row['share'])} |")
        sections.append("\n".join(lines))

    family_shares: dict[str, dict[str, float]] = {}
    for report in reports:
        exp = report["meta"]["experiment"]
        for row in family_table(report["frame"]).iter_rows(named=True):
            family_shares.setdefault(row["family"], {})[exp] = float(row["share"])
    families = sorted(family_shares, key=lambda family: -sum(family_shares[family].values()))
    family_lines = ["| family | " + " | ".join(f"`{r['meta']['experiment']}`" for r in reports) + " |",
                    "|---|" + "---:|" * len(reports)]
    for family in families:
        family_lines.append(f"| {family} | " + " | ".join(
            _fmt_pct(family_shares[family].get(r["meta"]["experiment"], 0.0)) for r in reports
        ) + " |")

    text = f"""# Feature importance: сравнение конфигов

> Каждый столбец — отдельный зафиксированный запуск. Сравнивать доли можно только
> с оговоркой: конфиги/наборы признаков различаются. Для выводов по одному запуску
> используйте `feature_importance_<experiment>.md`.

## Идентификация

{chr(10).join(meta_lines)}

## Топ-{top_n} по каждому запуску

{chr(10).join(sections)}

## Доли gain по группам

{chr(10).join(family_lines)}
"""
    path = report_dir / "feature_importance_comparison.md"
    path.write_text(text, encoding="utf-8")
    print(f"report: {path.relative_to(REPO_ROOT)}")
    return path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("experiments", nargs="+", help="finished run experiment ids")
    parser.add_argument("--top", type=int, default=20)
    args = parser.parse_args()

    cfg = load_config()
    reports = [load_run(cfg, experiment) for experiment in args.experiments]
    for report in reports:
        write_report(cfg, report, args.top)
    if len(reports) > 1:
        write_comparison(cfg, reports, min(args.top, 15))


if __name__ == "__main__":
    main()
