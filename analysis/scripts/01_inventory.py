"""01 — inventory, schema and basic data quality."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from analysis.src import plots
from analysis.src.common import (
    candidate_sample,
    feed_stats,
    load_config,
    save_csv,
    scan_raw,
    split_files,
)


ROLES = {
    "feed_id": "key",
    "timestamp": "key/time",
    "user_id": "key (not a feature)",
    "category_id": "feature/categorical",
    "f1": "feature/numeric",
    "f2": "feature/numeric",
    "f3": "feature/numeric",
    "f4": "feature/numeric",
    "f5": "feature/numeric",
    "pos": "train-only exposure artifact (not a feature)",
    "target": "label",
    "item_id__embedding_idx": "index (not a feature)",
    "item_id": "key (not a feature)",
    "user_embedding": "feature source",
    "history__item_id": "history key (not a feature)",
    "history__category_id": "history feature source",
    "history__event_type": "history feature source",
    "history__event_source": "history feature source",
    "history__item_id__embedding_idx": "history index (not a feature)",
}


def main() -> None:
    plots.setup_style()
    cfg = load_config()

    inv_rows = []
    schema_rows = []
    quality_rows = []
    code_rows = []
    null_rows = []

    for split in ("train", "val", "test"):
        files = split_files(cfg, split)
        lf = scan_raw(cfg, split)
        feeds = lf.select(pl.len()).collect(engine="streaming").item()
        candidates = lf.select(pl.col("item_id").list.len().sum()).collect(engine="streaming").item()
        meta = json.loads((cfg["data_dir"] / split / "item_embeddings" / "data.meta").read_text())
        n_rows, dim = meta["shape"]
        memmap_bytes = (cfg["data_dir"] / split / "item_embeddings" / "data.memmap").stat().st_size

        inv_rows.append(
            {
                "split": split,
                "parquet_files": len(files),
                "feeds": int(feeds),
                "candidates": int(candidates),
                "candidates_per_feed": round(candidates / feeds, 2),
                "embedding_rows": int(n_rows),
                "embedding_dim": int(dim),
                "embedding_dtype": meta["dtype"],
                "memmap_bytes": int(memmap_bytes),
                "memmap_gib": round(memmap_bytes / 1024**3, 2),
            }
        )

        if split == "train":
            schema = lf.collect_schema()
            for column, dtype in schema.items():
                schema_rows.append(
                    {
                        "column": column,
                        "dtype": str(dtype),
                        "role": ROLES.get(column, "unknown"),
                    }
                )

        # Feed-level missingness / quality.
        feeds_df = feed_stats(cfg, split, n=cfg["train_shards"] if split == "train" else None)
        quality_rows += [
            {"split": split, "issue": "feeds", "value": int(feeds_df.height)},
            {
                "split": split,
                "issue": "candidates_in_sample",
                "value": int(feeds_df["n_cand"].sum()),
            },
            {
                "split": split,
                "issue": "history_events_in_sample",
                "value": int(feeds_df["h_len"].sum()),
            },
            {
                "split": split,
                "issue": "empty_history_share",
                "value": round((feeds_df["h_len"] == 0).mean(), 6),
            },
            {
                "split": split,
                "issue": "missing_item_embedding_share",
                "value": round(
                    feeds_df["n_missing_item_emb"].sum() / feeds_df["n_cand"].sum(), 8
                ),
            },
            {
                "split": split,
                "issue": "missing_history_embedding_share",
                "value": round(
                    feeds_df["n_missing_hist_emb"].sum() / max(feeds_df["h_len"].sum(), 1), 8
                ),
            },
        ]
        if "n_pos" in feeds_df.columns:
            quality_rows += [
                {
                    "split": split,
                    "issue": "target_rate",
                    "value": round(feeds_df["n_pos"].sum() / feeds_df["n_cand"].sum(), 6),
                },
                {
                    "split": split,
                    "issue": "feeds_without_positives",
                    "value": int((feeds_df["n_pos"] == 0).sum()),
                },
                {
                    "split": split,
                    "issue": "positives_per_feed_mean",
                    "value": round(feeds_df["n_pos"].mean(), 4),
                },
                {
                    "split": split,
                    "issue": "positives_per_feed_max",
                    "value": int(feeds_df["n_pos"].max()),
                },
            ]

        # User embedding zero share (sample of feeds).
        n_files = cfg["train_shards"] if split == "train" else None
        users = scan_raw(cfg, split, n_files).select("user_embedding")
        users = users.head(cfg["sample_feeds"]).collect(engine="streaming")
        u = np.asarray(users["user_embedding"].to_list(), dtype=np.int8).astype(np.float32)
        un = np.linalg.norm(u, axis=1)
        quality_rows.append(
            {
                "split": split,
                "issue": "zero_user_embedding_share",
                "value": round(float((un == 0).mean()), 6),
            }
        )

        # Code ranges and null rates from a candidate sample.
        cand = candidate_sample(
            cfg,
            split,
            n_files=n_files,
            n=cfg["sample_candidates"],
            columns=["item_id", "category_id", "f1", "f2", "f3", "f4", "f5", "pos", "target", "item_id__embedding_idx"],
        )
        code_rows.append(
            {
                "split": split,
                "field": "category_id",
                "min": int(cand["category_id"].min()),
                "max": int(cand["category_id"].max()),
                "n_unique": int(cand["category_id"].n_unique()),
                "zero_share": round(float((cand["category_id"] == 0).mean()), 6),
            }
        )
        for col in cand.columns:
            null_rows.append(
                {
                    "split": split,
                    "column": col,
                    "null_share": round(float(cand[col].null_count() / max(cand.height, 1)), 8),
                }
            )
        if "pos" in cand.columns:
            quality_rows.append(
                {
                    "split": split,
                    "issue": "pos_null_share_in_sample",
                    "value": round(float(cand["pos"].null_count() / max(cand.height, 1)), 6),
                }
            )
        dups = cand.group_by(["feed_id", "item_id"]).len().filter(pl.col("len") > 1).height
        quality_rows.append({"split": split, "issue": "duplicate_pairs_in_sample", "value": int(dups)})

        # History event code ranges (first 2 files).
        hist = (
            scan_raw(cfg, split, 2)
            .select("history__event_type", "history__event_source", "history__category_id")
            .explode(["history__event_type", "history__event_source", "history__category_id"])
            .collect(engine="streaming")
        )
        for col in ("history__event_type", "history__event_source", "history__category_id"):
            code_rows.append(
                {
                    "split": split,
                    "field": col,
                    "min": int(hist[col].min()),
                    "max": int(hist[col].max()),
                    "n_unique": int(hist[col].n_unique()),
                    "zero_share": round(float((hist[col] == 0).mean()), 6),
                }
            )

    inventory = pl.DataFrame(inv_rows)
    schema = pl.DataFrame(schema_rows)
    quality = pl.DataFrame(quality_rows)
    codes = pl.DataFrame(code_rows)
    nulls = pl.DataFrame(null_rows)

    save_csv(inventory, cfg, "inventory.csv")
    save_csv(schema, cfg, "schema.csv")
    save_csv(quality, cfg, "quality_issues.csv")
    save_csv(codes, cfg, "code_ranges.csv")
    save_csv(nulls, cfg, "null_rates.csv")

    splits = inventory["split"].to_list()
    fig, axes = plots.plt.subplots(1, 2, figsize=(11, 4))
    axes[0].bar(splits, (inventory["feeds"] / 1e3).to_list(), color=plots.PALETTE[0])
    axes[0].set_title("Feeds per split")
    axes[0].set_ylabel("thousands of feeds")
    for i, v in enumerate((inventory["feeds"] / 1e3).to_list()):
        axes[0].text(i, v, f"{v:.1f}k", ha="center", va="bottom", fontsize=9)
    axes[1].bar(splits, (inventory["candidates"] / 1e6).to_list(), color=plots.PALETTE[1])
    axes[1].set_title("Candidates per split")
    axes[1].set_ylabel("millions of candidates")
    for i, v in enumerate((inventory["candidates"] / 1e6).to_list()):
        axes[1].text(i, v, f"{v:.1f}M", ha="center", va="bottom", fontsize=9)
    plots.save(fig, cfg, "01_split_sizes.png")
    plots.bar(
        inventory["split"].to_list(),
        (inventory["memmap_bytes"] / 1024**3).to_list(),
        cfg,
        "02_memmap_size.png",
        "Item embedding memmap size",
        "split",
        "GiB",
        color=plots.PALETTE[2],
    )

    print("\nInventory:")
    print(inventory)
    print("\nQuality issues:")
    print(quality)


if __name__ == "__main__":
    main()
