"""Step 2.0: audit temporal split (< 2026-09-17 MSK vs >= 2026-09-17 MSK) across all train shards and val."""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import polars as pl

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))

from avito_rank.features.item_stats import MSK, msk_timestamp  # noqa: E402
from avito_rank.loaders.reader import impression_files  # noqa: E402

DEFAULT_CUTOFF = "2026-09-17"
MIN_PRE_SPLIT_FEEDS = 200_000


def _fmt_msk(ts: int | None) -> str | None:
    if ts is None:
        return None
    return datetime.fromtimestamp(int(ts), tz=MSK).strftime("%Y-%m-%d %H:%M:%S %Z")


def _unique_users(chunks: list[np.ndarray]) -> np.ndarray:
    if not chunks:
        return np.empty(0, dtype=np.int64)
    return np.unique(np.concatenate(chunks).astype(np.int64, copy=False))


def audit_temporal_split(
    train_files: list[Path],
    val_files: list[Path],
    cutoff_date: str = DEFAULT_CUTOFF,
    gbdt_train_files: int = 170,
    min_pre_split_feeds: int = MIN_PRE_SPLIT_FEEDS,
) -> dict:
    """Compute feed, user, history, event-type, and overlap statistics around `cutoff_date` MSK."""
    cutoff_ts = msk_timestamp(cutoff_date)
    cols = [
        "timestamp",
        "user_id",
        "item_id",
        "history__event_type",
        "history__item_id__embedding_idx",
    ]

    train_ts_min: int | None = None
    train_ts_max: int | None = None
    pre_feeds = 0
    pre_events = 0
    pre_valid_emb = 0
    pre_zero_user_feeds = 0
    pre_hist_lens: list[np.ndarray] = []
    pre_user_chunks: list[np.ndarray] = []
    event_counts = np.zeros(32, dtype=np.int64)

    gbdt_feeds = 0
    gbdt_candidates = 0
    gbdt_events = 0
    gbdt_user_chunks: list[np.ndarray] = []

    post_all_feeds = 0
    post_all_events = 0
    post_all_user_chunks: list[np.ndarray] = []

    for idx, path in enumerate(train_files):
        df = pl.read_parquet(path, columns=cols)
        if df.is_empty():
            continue
        ts_min = int(df["timestamp"].min())
        ts_max = int(df["timestamp"].max())
        train_ts_min = ts_min if train_ts_min is None else min(train_ts_min, ts_min)
        train_ts_max = ts_max if train_ts_max is None else max(train_ts_max, ts_max)

        pre_df = df.filter(pl.col("timestamp") < cutoff_ts)
        if pre_df.height:
            pre_feeds += pre_df.height
            pre_zero_user_feeds += int((pre_df["user_id"] == 0).sum())
            pre_user_chunks.append(pre_df["user_id"].unique().to_numpy())
            hlens = pre_df["history__event_type"].list.len().to_numpy().astype(np.int32)
            pre_hist_lens.append(hlens)
            n_ev = int(hlens.sum())
            pre_events += n_ev
            if n_ev:
                ev = pre_df["history__event_type"].explode().drop_nulls().to_numpy()
                if len(ev):
                    if int(ev.max()) >= len(event_counts):
                        event_counts = np.pad(event_counts, (0, int(ev.max()) + 1 - len(event_counts)))
                    event_counts += np.bincount(ev.astype(np.int64, copy=False), minlength=len(event_counts))
                emb_idx = pre_df["history__item_id__embedding_idx"].explode().drop_nulls().to_numpy()
                pre_valid_emb += int((emb_idx >= 0).sum())

        post_df = df.filter(pl.col("timestamp") >= cutoff_ts)
        if post_df.height:
            p_events = int(post_df["history__event_type"].list.len().sum())
            p_users = post_df["user_id"].unique().to_numpy()
            post_all_feeds += post_df.height
            post_all_events += p_events
            post_all_user_chunks.append(p_users)
            if idx < gbdt_train_files:
                gbdt_feeds += post_df.height
                gbdt_candidates += int(post_df["item_id"].list.len().sum())
                gbdt_events += p_events
                gbdt_user_chunks.append(p_users)

        if (idx + 1) % 128 == 0:
            pre_user_chunks = [_unique_users(pre_user_chunks)]
            gbdt_user_chunks = [_unique_users(gbdt_user_chunks)]
            post_all_user_chunks = [_unique_users(post_all_user_chunks)]

    pre_users = _unique_users(pre_user_chunks)
    gbdt_users = _unique_users(gbdt_user_chunks)
    post_all_users = _unique_users(post_all_user_chunks)

    all_pre_lens = np.concatenate(pre_hist_lens) if pre_hist_lens else np.empty(0, dtype=np.int32)
    pre_nz = pre_users[pre_users != 0]
    gbdt_nz = gbdt_users[gbdt_users != 0]
    post_all_nz = post_all_users[post_all_users != 0]
    overlap_gbdt_nz = np.intersect1d(pre_nz, gbdt_nz, assume_unique=True)
    overlap_all_post_nz = np.intersect1d(pre_nz, post_all_nz, assume_unique=True)

    val_ts_min: int | None = None
    val_ts_max: int | None = None
    val_feeds = 0
    val_events = 0
    val_valid_emb = 0
    val_user_chunks: list[np.ndarray] = []
    for path in val_files:
        vdf = pl.read_parquet(path, columns=["timestamp", "user_id", "history__item_id__embedding_idx"])
        if vdf.is_empty():
            continue
        ts_min = int(vdf["timestamp"].min())
        ts_max = int(vdf["timestamp"].max())
        val_ts_min = ts_min if val_ts_min is None else min(val_ts_min, ts_min)
        val_ts_max = ts_max if val_ts_max is None else max(val_ts_max, ts_max)
        val_feeds += vdf.height
        val_user_chunks.append(vdf["user_id"].unique().to_numpy())
        hlens = vdf["history__item_id__embedding_idx"].list.len().to_numpy()
        n_ev = int(hlens.sum())
        val_events += n_ev
        if n_ev:
            emb_idx = vdf["history__item_id__embedding_idx"].explode().drop_nulls().to_numpy()
            val_valid_emb += int((emb_idx >= 0).sum())

    val_users = _unique_users(val_user_chunks)
    val_nz = val_users[val_users != 0]
    overlap_val_nz = np.intersect1d(pre_nz, val_nz, assume_unique=True)

    nonzero_codes = np.flatnonzero(event_counts)
    event_distribution = [
        {
            "event_type": int(code),
            "count": int(event_counts[code]),
            "share": float(event_counts[code] / pre_events) if pre_events else 0.0,
        }
        for code in nonzero_codes
    ]

    return {
        "cutoff_msk": f"{cutoff_date} 00:00:00 MSK",
        "cutoff_ts": cutoff_ts,
        "train_shards": len(train_files),
        "val_shards": len(val_files),
        "gbdt_train_shards": min(gbdt_train_files, len(train_files)),
        "timestamp_range": {
            "train_min_ts": train_ts_min,
            "train_max_ts": train_ts_max,
            "train_min_msk": _fmt_msk(train_ts_min),
            "train_max_msk": _fmt_msk(train_ts_max),
            "val_min_ts": val_ts_min,
            "val_max_ts": val_ts_max,
            "val_min_msk": _fmt_msk(val_ts_min),
            "val_max_msk": _fmt_msk(val_ts_max),
            "strictly_before_val": (
                train_ts_max is not None and val_ts_min is not None and train_ts_max < val_ts_min
            ),
        },
        "pre_split": {
            "feeds": int(pre_feeds),
            "zero_user_feeds": int(pre_zero_user_feeds),
            "unique_users_all": int(len(pre_users)),
            "unique_users_nonzero": int(len(pre_nz)),
            "history_events": int(pre_events),
            "valid_emb_events": int(pre_valid_emb),
            "valid_emb_share": float(pre_valid_emb / pre_events) if pre_events else 0.0,
            "history_len_mean": float(all_pre_lens.mean()) if len(all_pre_lens) else 0.0,
            "history_len_median": float(np.median(all_pre_lens)) if len(all_pre_lens) else 0.0,
            "history_len_p90": float(np.quantile(all_pre_lens, 0.9)) if len(all_pre_lens) else 0.0,
            "empty_history_feeds": int((all_pre_lens == 0).sum()) if len(all_pre_lens) else 0,
            "event_type_distribution": event_distribution,
        },
        "gbdt_train": {
            "shards": min(gbdt_train_files, len(train_files)),
            "feeds": int(gbdt_feeds),
            "candidates": int(gbdt_candidates),
            "unique_users_all": int(len(gbdt_users)),
            "unique_users_nonzero": int(len(gbdt_nz)),
            "history_events": int(gbdt_events),
        },
        "post_split_all_shards": {
            "feeds": int(post_all_feeds),
            "unique_users_all": int(len(post_all_users)),
            "unique_users_nonzero": int(len(post_all_nz)),
            "history_events": int(post_all_events),
        },
        "val": {
            "feeds": int(val_feeds),
            "unique_users_all": int(len(val_users)),
            "unique_users_nonzero": int(len(val_nz)),
            "history_events": int(val_events),
            "valid_emb_share": float(val_valid_emb / val_events) if val_events else 0.0,
        },
        "user_overlap": {
            "pre_vs_gbdt_nonzero": int(len(overlap_gbdt_nz)),
            "share_of_gbdt_nonzero": float(len(overlap_gbdt_nz) / len(gbdt_nz)) if len(gbdt_nz) else 0.0,
            "share_of_pre_nonzero": float(len(overlap_gbdt_nz) / len(pre_nz)) if len(pre_nz) else 0.0,
            "pre_vs_post_all_nonzero": int(len(overlap_all_post_nz)),
            "share_of_post_all_nonzero": float(len(overlap_all_post_nz) / len(post_all_nz)) if len(post_all_nz) else 0.0,
            "pre_vs_val_nonzero": int(len(overlap_val_nz)),
            "share_of_val_nonzero": float(len(overlap_val_nz) / len(val_nz)) if len(val_nz) else 0.0,
        },
        "stop_gate": {
            "min_pre_split_feeds": int(min_pre_split_feeds),
            "passed": bool(pre_feeds >= min_pre_split_feeds),
        },
    }


def render_markdown(report: dict) -> str:
    ts = report["timestamp_range"]
    pre = report["pre_split"]
    gbdt = report["gbdt_train"]
    post = report["post_split_all_shards"]
    val = report["val"]
    ov = report["user_overlap"]
    gate = report["stop_gate"]
    lines = [
        "# Шаг 2.0: разведка временного сплита (все 512 train-шардов и val)",
        "",
        f"- **Граница:** `{report['cutoff_msk']}` (unix `{report['cutoff_ts']}`)",
        f"- **Диапазон train (512 шардов):** `{ts['train_min_msk']}` → `{ts['train_max_msk']}`",
        f"- **Диапазон val (64 шарда):** `{ts['val_min_msk']}` → `{ts['val_max_msk']}`",
        f"- **Временная чистота (`max(train) < min(val)`):** `{ts['strictly_before_val']}`",
        f"- **Stop/Go гейт (`pre_split >= {gate['min_pre_split_feeds']:,}` лент):** **{'GO' if gate['passed'] else 'STOP'}** ({pre['feeds']:,} лент)",
        "",
        "## Объёмы сплитов",
        "",
        "| Срез | Шардов | Лент | Уник. `user_id` (`!= 0`) | Событий `history__*` | Доля `emb_idx >= 0` |",
        "|---|---:|---:|---:|---:|---:|",
        f"| `pre_split` (`< 2026-09-17`) | {report['train_shards']} | {pre['feeds']:,} | {pre['unique_users_nonzero']:,} | {pre['history_events']:,} | {pre['valid_emb_share']:.4%} |",
        f"| `gbdt_train` (`>= 2026-09-17`, первые {gbdt['shards']}) | {gbdt['shards']} | {gbdt['feeds']:,} | {gbdt['unique_users_nonzero']:,} | {gbdt['history_events']:,} | — |",
        f"| `post_split` (`>= 2026-09-17`, все {report['train_shards']}) | {report['train_shards']} | {post['feeds']:,} | {post['unique_users_nonzero']:,} | {post['history_events']:,} | — |",
        f"| `val` | {report['val_shards']} | {val['feeds']:,} | {val['unique_users_nonzero']:,} | {val['history_events']:,} | {val['valid_emb_share']:.4%} |",
        "",
        f"- Проверка `gbdt_train` кандидатов: **{gbdt['candidates']:,}** (ожидаемо `19,627,168` для 251,726 лент `blend-covis`).",
        f"- Длина истории в `pre_split`: средняя **{pre['history_len_mean']:.2f}**, медиана **{pre['history_len_median']:.1f}**, p90 **{pre['history_len_p90']:.1f}**, пустых историй **{pre['empty_history_feeds']:,}** ({pre['empty_history_feeds'] / max(pre['feeds'], 1):.2%}).",
        "",
        "## Пересечение `user_id` (`!= 0`)",
        "",
        f"- `pre_split ∩ gbdt_train`: **{ov['pre_vs_gbdt_nonzero']:,}** пользователей ({ov['share_of_gbdt_nonzero']:.2%} от пользователей `gbdt_train`, {ov['share_of_pre_nonzero']:.2%} от `pre_split`).",
        f"- `pre_split ∩ post_split (512)`: **{ov['pre_vs_post_all_nonzero']:,}** пользователей ({ov['share_of_post_all_nonzero']:.2%} от `post_split`).",
        f"- `pre_split ∩ val`: **{ov['pre_vs_val_nonzero']:,}** пользователей ({ov['share_of_val_nonzero']:.2%} от `val`).",
        "",
        "## Распределение `history__event_type` в `pre_split`",
        "",
        "| Код события | Число событий | Доля |",
        "|---:|---:|---:|",
    ]
    for item in pre["event_type_distribution"]:
        lines.append(f"| {item['event_type']} | {item['count']:,} | {item['share']:.4%} |")
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cutoff", default=DEFAULT_CUTOFF)
    parser.add_argument("--gbdt-train-files", type=int, default=170)
    parser.add_argument("--json-out", type=Path, default=REPO_ROOT / "analysis" / "outputs" / "csv" / "temporal_split_audit.json")
    parser.add_argument("--md-out", type=Path, default=REPO_ROOT / "analysis" / "outputs" / "report" / "temporal_split_audit.md")
    args = parser.parse_args()

    report = audit_temporal_split(
        impression_files("train"),
        impression_files("val"),
        cutoff_date=args.cutoff,
        gbdt_train_files=args.gbdt_train_files,
    )
    args.json_out.parent.mkdir(parents=True, exist_ok=True)
    args.md_out.parent.mkdir(parents=True, exist_ok=True)
    args.json_out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    md = render_markdown(report)
    args.md_out.write_text(md, encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main()
