"""03b — history event type / source / category distributions."""
from __future__ import annotations

import sys
from pathlib import Path

import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from analysis.src import plots
from analysis.src.common import load_config, save_csv, scan_raw


def history_counts(cfg: dict, split: str, n_files: int | None) -> pl.DataFrame:
    lf = scan_raw(cfg, split, n_files)
    cols = ["history__event_type", "history__event_source", "history__category_id"]
    df = lf.select(*cols).explode(cols).collect(engine="streaming")
    rows = []
    total = df.height
    for col in cols:
        vc = df[col].value_counts().sort("count", descending=True)
        for row in vc.iter_rows(named=True):
            rows.append(
                {
                    "split": split,
                    "field": col,
                    "value": int(row[col]),
                    "count": int(row["count"]),
                    "share": row["count"] / total if total else 0.0,
                }
            )
    return pl.DataFrame(rows)


def main() -> None:
    plots.setup_style()
    cfg = load_config()

    parts = [
        history_counts(cfg, "train", cfg["train_shards"]),
        history_counts(cfg, "val", None),
        history_counts(cfg, "test", None),
    ]
    dist = pl.concat(parts)
    save_csv(dist, cfg, "history_event_distribution.csv")

    for field, name, title in (
        ("history__event_type", "44_history_event_types.png", "History event types"),
        ("history__event_source", "45_history_event_sources.png", "History event sources"),
        ("history__category_id", "46_history_categories.png", "History categories"),
    ):
        sub = dist.filter(pl.col("field") == field)
        # top values by train volume
        top = (
            sub.filter(pl.col("split") == "train")
            .sort("count", descending=True)
            .head(15)["value"]
            .to_list()
        )
        series = {}
        for split in ("train", "val", "test"):
            part = sub.filter((pl.col("split") == split) & pl.col("value").is_in(top))
            mapping = {int(r["value"]): float(r["share"]) * 100 for r in part.iter_rows(named=True)}
            series[split] = [mapping.get(int(v), 0.0) for v in top]
        plots.grouped_bar(
            [str(v) for v in top],
            series,
            cfg,
            name,
            title,
            "code",
            "share of events, %",
            figsize=(10, 4),
        )

    print("\nHistory distribution (top-10 per field):")
    for field in dist["field"].unique().to_list():
        print(f"\n{field}:")
        print(dist.filter(pl.col("field") == field).head(10))


if __name__ == "__main__":
    main()
