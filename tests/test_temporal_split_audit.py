"""Unit tests for Step 2.0 temporal split audit script."""
import importlib.util
from pathlib import Path

import polars as pl

from avito_rank.features.item_stats import msk_timestamp

SCRIPT = Path(__file__).resolve().parents[1] / "analysis" / "scripts" / "15_temporal_split_audit.py"
SPEC = importlib.util.spec_from_file_location("temporal_split_audit", SCRIPT)
AUDIT = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(AUDIT)


def _write_shard(path: Path, rows: list[dict]) -> None:
    schema = {
        "feed_id": pl.Int32,
        "timestamp": pl.Int32,
        "user_id": pl.Int32,
        "item_id": pl.List(pl.Int32),
        "history__event_type": pl.List(pl.Int8),
        "history__item_id__embedding_idx": pl.List(pl.Int32),
    }
    pl.DataFrame(rows, schema=schema, orient="row").write_parquet(path)


def test_audit_temporal_split_counts_overlap_and_gate(tmp_path):
    t_pre_1 = msk_timestamp("2026-09-10") + 10
    t_pre_2 = msk_timestamp("2026-09-16") + 10
    t_post = msk_timestamp("2026-09-17") + 10
    t_val = msk_timestamp("2026-09-22") + 10

    shard0 = tmp_path / "part-000.parquet"
    shard1 = tmp_path / "part-001.parquet"
    val_shard = tmp_path / "val-000.parquet"

    _write_shard(shard0, [
        {"feed_id": 1, "timestamp": t_pre_1, "user_id": 10, "item_id": [1, 2],
         "history__event_type": [1, 2], "history__item_id__embedding_idx": [0, -1]},
        {"feed_id": 2, "timestamp": t_post, "user_id": 10, "item_id": [3, 4, 5],
         "history__event_type": [1], "history__item_id__embedding_idx": [1]},
    ])
    _write_shard(shard1, [
        {"feed_id": 3, "timestamp": t_pre_2, "user_id": 20, "item_id": [6],
         "history__event_type": [1, 3, 3, 2], "history__item_id__embedding_idx": [2, 3, -1, 4]},
        {"feed_id": 4, "timestamp": t_post, "user_id": 30, "item_id": [7],
         "history__event_type": [], "history__item_id__embedding_idx": []},
    ])
    _write_shard(val_shard, [
        {"feed_id": 5, "timestamp": t_val, "user_id": 10, "item_id": [8, 9],
         "history__event_type": [1, 2], "history__item_id__embedding_idx": [5, -1]},
    ])

    report = AUDIT.audit_temporal_split(
        [shard0, shard1], [val_shard], cutoff_date="2026-09-17", gbdt_train_files=1, min_pre_split_feeds=2
    )
    assert report["timestamp_range"]["train_min_ts"] == t_pre_1
    assert report["timestamp_range"]["train_max_ts"] == t_post
    assert report["timestamp_range"]["val_min_ts"] == t_val
    assert report["timestamp_range"]["strictly_before_val"] is True

    pre = report["pre_split"]
    assert pre["feeds"] == 2
    assert pre["unique_users_nonzero"] == 2
    assert pre["history_events"] == 6
    assert pre["valid_emb_events"] == 4
    assert pre["history_len_mean"] == 3.0
    assert pre["history_len_median"] == 3.0
    assert {x["event_type"]: x["count"] for x in pre["event_type_distribution"]} == {1: 2, 2: 2, 3: 2}

    assert report["gbdt_train"]["feeds"] == 1
    assert report["gbdt_train"]["candidates"] == 3
    assert report["post_split_all_shards"]["feeds"] == 2
    assert report["user_overlap"]["pre_vs_gbdt_nonzero"] == 1
    assert report["user_overlap"]["pre_vs_val_nonzero"] == 1
    assert report["stop_gate"]["passed"] is True
    md = AUDIT.render_markdown(report)
    assert "GO" in md and "pre_split" in md
