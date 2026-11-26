"""Export frozen HistorySASRec features (`seq_sasrec_v1`) as an extra_feature_versions cache."""
import json
import time
from pathlib import Path

import numpy as np
import polars as pl
import torch
from loguru import logger

from ..core.paths import feature_dir
from ..features.item_stats import msk_timestamp
from ..loaders.embeddings import gather, load_embeddings
from ..loaders.reader import impression_files
from .data import HISTORY_COLUMNS, collate_history_rows, prepare_oldest_first
from .sasrec import HistorySASRec, N_CATEGORY

SEQ_COLUMNS = [
    "seq_cos",
    "seq_zscore",
    "seq_rank_pct",
    "seq_diff_max",
    "seq_diff_mean",
    "seq_cat_logit",
    "seq_last_cos_delta",
]


def load_sasrec(model_dir: Path, device: torch.device | str = "cpu") -> tuple[HistorySASRec, dict]:
    model_dir = Path(model_dir)
    meta = json.loads((model_dir / "sasrec.json").read_text())
    model = HistorySASRec(**meta["model"])
    model.load_state_dict(torch.load(model_dir / "sasrec.pt", map_location="cpu", weights_only=True))
    model.to(device)
    model.eval()
    return model, meta


def _feed_context_stats(seq_cos: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Within-feed zscore, percentile rank in (0, 1], diff_max, diff_mean over finite values."""
    n = len(seq_cos)
    nan = np.full(n, np.nan, dtype=np.float32)
    finite = np.isfinite(seq_cos)
    k = int(finite.sum())
    if k == 0:
        return nan, nan.copy(), nan.copy(), nan.copy()

    vals = seq_cos[finite].astype(np.float64)
    mean = float(vals.mean())
    std = float(vals.std(ddof=0))
    vmax = float(vals.max())

    zscore = nan.copy()
    zscore[finite] = ((vals - mean) / std if std > 0 else np.zeros(k, dtype=np.float64)).astype(np.float32)

    # Average rank in [1..k] normalized by k -> (0, 1], deterministic tie handling
    order = np.argsort(vals, kind="mergesort")
    sorted_vals = vals[order]
    ranks_sorted = np.empty(k, dtype=np.float64)
    i = 0
    while i < k:
        j = i + 1
        while j < k and sorted_vals[j] == sorted_vals[i]:
            j += 1
        avg_rank = 0.5 * ((i + 1) + j)
        ranks_sorted[i:j] = avg_rank / k
        i = j
    ranks = np.empty(k, dtype=np.float64)
    ranks[order] = ranks_sorted
    rank_pct = nan.copy()
    rank_pct[finite] = ranks.astype(np.float32)

    diff_max = nan.copy()
    diff_max[finite] = (vals - vmax).astype(np.float32)

    diff_mean = nan.copy()
    diff_mean[finite] = (vals - mean).astype(np.float32)
    return zscore, rank_pct, diff_max, diff_mean


@torch.inference_mode()
def score_shard_seq_features(
    model: HistorySASRec,
    path: Path,
    split: str,
    *,
    table: np.ndarray | None = None,
    from_ts: int | None = None,
    batch_feeds: int = 256,
    device: torch.device | str = "cuda",
    amp: bool = True,
) -> pl.DataFrame:
    """Compute SEQ_COLUMNS for every (feed_id, item_id) row of one raw impression shard."""
    dev = torch.device(device)
    if table is None:
        table = load_embeddings(split)
    df = pl.read_parquet(
        path,
        columns=["feed_id", "timestamp", "item_id", "category_id", "item_id__embedding_idx", *HISTORY_COLUMNS],
    )
    feed_ids = df["feed_id"].to_numpy()
    timestamps = df["timestamp"].to_numpy()
    item_lists = df["item_id"].to_list()
    cat_lists = df["category_id"].to_list()
    c_idx_lists = df["item_id__embedding_idx"].to_list()
    hist_cols = [df[c].to_list() for c in HISTORY_COLUMNS]

    eligible = np.ones(len(feed_ids), dtype=bool) if from_ts is None else (timestamps >= from_ts)
    eligible_idx = np.flatnonzero(eligible)

    seq_vecs = np.zeros((len(feed_ids), 128), dtype=np.float32)
    cat_logprobs = np.full((len(feed_ids), N_CATEGORY), np.nan, dtype=np.float32)
    hist_lengths = np.zeros(len(feed_ids), dtype=np.int32)

    if len(eligible_idx):
        rows = [
            prepare_oldest_first(*(hist_cols[c][i] for c in range(len(HISTORY_COLUMNS))), model.max_len)
            for i in eligible_idx
        ]
        for start in range(0, len(rows), batch_feeds):
            end = min(start + batch_feeds, len(rows))
            batch = collate_history_rows(rows[start:end], table, include_targets=False)
            h_emb = torch.as_tensor(batch["h_emb"], device=dev)
            h_missing = torch.as_tensor(batch["h_missing"], device=dev)
            h_cat = torch.as_tensor(batch["h_category"], device=dev)
            h_type = torch.as_tensor(batch["h_type"], device=dev)
            h_src = torch.as_tensor(batch["h_source"], device=dev)
            lengths = torch.as_tensor(batch["lengths"], device=dev)
            with torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=amp and dev.type == "cuda"):
                svec, clog = model.encode_last(h_emb, h_missing, h_cat, h_type, h_src, lengths)
            slot = eligible_idx[start:end]
            hist_lengths[slot] = batch["lengths"].astype(np.int32)
            seq_vecs[slot] = svec.float().cpu().numpy()
            if clog is not None:
                lse = torch.log_softmax(clog.float(), dim=-1).cpu().numpy()
                has_h = batch["lengths"] > 0
                cat_logprobs[slot[has_h]] = lse[has_h]

    total_rows = sum(len(x) for x in item_lists)
    out_feed = np.empty(total_rows, dtype=feed_ids.dtype)
    out_item = np.empty(total_rows, dtype=np.int32)
    out_cols = {c: np.full(total_rows, np.nan, dtype=np.float32) for c in SEQ_COLUMNS}

    offset = 0
    for f_pos in range(len(feed_ids)):
        items = np.asarray(item_lists[f_pos], dtype=np.int32)
        m = len(items)
        out_feed[offset : offset + m] = feed_ids[f_pos]
        out_item[offset : offset + m] = items
        if not eligible[f_pos] or hist_lengths[f_pos] == 0:
            offset += m
            continue

        cats = np.asarray(cat_lists[f_pos], dtype=np.int16)
        c_idx = np.asarray(c_idx_lists[f_pos], dtype=np.int32)
        c_raw, c_ok = gather(table, c_idx)

        seq_cos = np.full(m, np.nan, dtype=np.float32)
        if c_ok.any():
            c_embs_t = torch.as_tensor(c_raw[c_ok], device=dev)
            c_cats_t = torch.as_tensor(cats[c_ok], device=dev)
            with torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=amp and dev.type == "cuda"):
                c_vecs = model.encode_candidates(c_embs_t, c_cats_t).float().cpu().numpy()
            seq_cos[c_ok] = c_vecs @ seq_vecs[f_pos]

        zscore, rank_pct, diff_max, diff_mean = _feed_context_stats(seq_cos)
        out_cols["seq_cos"][offset : offset + m] = seq_cos
        out_cols["seq_zscore"][offset : offset + m] = zscore
        out_cols["seq_rank_pct"][offset : offset + m] = rank_pct
        out_cols["seq_diff_max"][offset : offset + m] = diff_max
        out_cols["seq_diff_mean"][offset : offset + m] = diff_mean

        if model.use_cat_head:
            cat_idx = np.clip(cats.astype(np.int64) + 128, 0, N_CATEGORY - 1)
            out_cols["seq_cat_logit"][offset : offset + m] = cat_logprobs[f_pos, cat_idx]

        # Cosine to newest valid item in history (stored newest-first in hist_cols[4]).
        h_emb_idx = np.asarray(hist_cols[4][f_pos], dtype=np.int32)
        valid_h = h_emb_idx[h_emb_idx >= 0]
        if len(valid_h) and c_ok.any():
            last_vec = table[int(valid_h[0])].astype(np.float32)
            last_norm = float(np.linalg.norm(last_vec))
            if last_norm > 0:
                last_unit = last_vec / last_norm
                c_norms = np.linalg.norm(c_raw[c_ok], axis=1, keepdims=True)
                c_unit = c_raw[c_ok] / np.maximum(c_norms, 1e-12)
                last_cos = np.full(m, np.nan, dtype=np.float32)
                last_cos[c_ok] = c_unit @ last_unit
                out_cols["seq_last_cos_delta"][offset : offset + m] = seq_cos - last_cos

        offset += m

    data = {"feed_id": out_feed, "item_id": out_item}
    for name in SEQ_COLUMNS:
        data[name] = out_cols[name]
    return pl.DataFrame(data)


def export_sasrec_features(
    model_dir: Path,
    version: str = "seq_sasrec_v1",
    *,
    splits: tuple[str, ...] = ("train", "val", "test"),
    train_files: int = 170,
    train_from: str = "2026-09-17",
    batch_feeds: int = 256,
    device: str = "cuda",
    amp: bool = True,
) -> Path:
    """Export `seq_*` feature shards for `extra_feature_versions`."""
    dev = torch.device(device if torch.cuda.is_available() or device == "cpu" else "cpu")
    model, meta = load_sasrec(model_dir, device=dev)
    until = meta["train"]["until"]
    if train_from < until:
        raise ValueError(f"train_from={train_from!r} must be >= SASRec training cutoff until={until!r}")

    for split in splits:
        out = feature_dir(version, split)
        out.mkdir(parents=True, exist_ok=True)
        manifest = {
            "version": version,
            "kind": "seq",
            "until": until,
            "train_from": train_from,
            "train_files": train_files,
            "columns": SEQ_COLUMNS,
            "model_dir": str(Path(model_dir).resolve()),
            "split": split,
        }
        (out / "_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        files = impression_files(split)[:train_files] if (split == "train" and train_files) else impression_files(split)
        from_ts = msk_timestamp(train_from) if split == "train" else None
        table = load_embeddings(split)
        started = time.time()
        for i, path in enumerate(files):
            target = out / f"{i:04d}.parquet"
            if target.exists():
                continue
            frame = score_shard_seq_features(
                model,
                path,
                split,
                table=table,
                from_ts=from_ts,
                batch_feeds=batch_feeds,
                device=dev,
                amp=amp and dev.type == "cuda",
            )
            tmp = target.with_suffix(".tmp")
            frame.write_parquet(tmp)
            tmp.rename(target)
            if (i + 1) % 20 == 0 or (i + 1) == len(files):
                logger.info(f"seq export {split}: {i + 1}/{len(files)} shards, {time.time() - started:.0f}s")
    return feature_dir(version, splits[0]).parent


def seq_train_from(version: str) -> str | None:
    """First MSK date with sequential encoder scores in `version` (None if not a `seq` cache)."""
    path = feature_dir(version, "train") / "_manifest.json"
    if not path.exists():
        return None
    manifest = json.loads(path.read_text())
    return manifest["train_from"] if manifest.get("kind") == "seq" else None
