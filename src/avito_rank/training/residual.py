"""Pairwise Solo residual ranker for long-feed error correction (config key `residual`, H-087).

Frozen `solo_run` scores the held-out train window (`train_from`..`train_until`) on long feeds
(`[min_feed_size, max_feed_size]`). For every target ranked at or below `positive_min_rank`, up to
`negatives_per_positive` higher-ranked non-targets form pairwise training pairs. A small MLP
predicts a scalar correction from `solo_z`, the top-`top_history` valid cosine similarities (plus
their validity mask), optional event recencies (`use_recency`), and optional `rank_gap` vs a
frozen `secondary_run`. Five user-level folds are averaged on `val` and `test` and added to
in-feed z-scored `stage2_run` scores on long feeds with coefficient `residual_weight`.
"""
import copy
import json
import os
import time
from pathlib import Path

import numpy as np
import polars as pl
import torch
import torch.nn as nn
import torch.nn.functional as F
from loguru import logger

from ..core.config import Config
from ..core.paths import feature_dir, run_dir, work_dir
from ..core.registry import HOOKS
from ..features.base import EPS
from ..features.covis import covis_train_from
from ..features.gd1 import gd1_train_from
from ..features.item_stats import item_stats_table
from ..features.sid import sid_train_from
from ..features.tabular import _date_filter, _load_shard, pos_averaged, pos_inference_values
from ..features.user_cat_stats import user_cat_stats_table
from ..loaders.embeddings import load_embeddings
from ..loaders.reader import impression_files, scan_split
from ..models.lgbm import load_model
from ..nn.data import CANDIDATE, HISTORY, MAX_HISTORY, _build_block
from ..predictors import predict_split
from .cv import user_folds
from .nn import block_frame, build_model, predict_nn, score_block
from .runner import Runner, finish, prepare_run

DEFAULTS = dict(
    solo_run="E-20261129-solo-pretrain",
    stage2_run="E-20261130-stage2-all-diverse",
    train_from="2026-09-17",
    train_until="2026-09-20",
    min_feed_size=101,
    max_feed_size=300,
    top_history=8,
    positive_min_rank=31,
    negatives_per_positive=4,
    fold_count=5,
    fold_seed=0,
    use_recency=False,
    secondary_run=None,
    residual_weight=0.10,
    train_files=0,
    hidden_dim=64,
    dropout=0.1,
    lr=1e-3,
    weight_decay=1e-4,
    epochs=20,
    patience=4,
    batch_size=2048,
    device="cuda",
    aged_pred_name="val_aged.parquet",
)


def residual_config(cfg: Config) -> dict:
    """Validate and merge `cfg.residual` with defaults."""
    raw = dict(cfg.residual)
    unknown = set(raw) - set(DEFAULTS)
    if unknown:
        raise ValueError(f"residual: unknown keys {sorted(unknown)}")
    params = {**DEFAULTS, **raw}
    for key in ("solo_run", "stage2_run", "train_from", "train_until"):
        if not params.get(key):
            raise ValueError(f"residual.{key} must be set")
    if params["train_until"] <= params["train_from"]:
        raise ValueError("residual.train_until must be after residual.train_from")
    if int(params["min_feed_size"]) < 1 or int(params["max_feed_size"]) < int(params["min_feed_size"]):
        raise ValueError("residual feed size bounds must satisfy 1 <= min_feed_size <= max_feed_size")
    if int(params["top_history"]) < 1 or int(params["positive_min_rank"]) < 2:
        raise ValueError("residual.top_history >= 1 and residual.positive_min_rank >= 2 are required")
    if int(params["negatives_per_positive"]) < 1 or int(params["fold_count"]) < 2:
        raise ValueError("residual.negatives_per_positive >= 1 and residual.fold_count >= 2 are required")
    if float(params["residual_weight"]) < 0 or float(params["lr"]) <= 0 or float(params["weight_decay"]) < 0:
        raise ValueError("residual_weight, lr and weight_decay must be valid non-negative/positive floats")
    if int(params["hidden_dim"]) < 1 or int(params["epochs"]) < 1 or int(params["batch_size"]) < 1:
        raise ValueError("residual.hidden_dim, epochs and batch_size must be positive")
    if int(params["train_files"]) < 0 or int(params["patience"]) < 0 or not 0.0 <= float(params["dropout"]) < 1.0:
        raise ValueError("residual.train_files/patience must be non-negative and dropout in [0, 1)")
    return params


def residual_feature_names(top_history: int, use_recency: bool, has_secondary: bool) -> list[str]:
    names = ["solo_z"]
    names.extend(f"cos_{i}" for i in range(top_history))
    names.extend(f"mask_{i}" for i in range(top_history))
    if use_recency:
        names.extend(f"recency_{i}" for i in range(top_history))
    if has_secondary:
        names.append("rank_gap")
    return names


class ResidualMLP(nn.Module):
    """Scalar residual head with per-fold standardization buffers and zero-init output."""

    def __init__(self, in_features: int, hidden_dim: int = 64, dropout: float = 0.1):
        super().__init__()
        self.register_buffer("mean", torch.zeros(in_features, dtype=torch.float32))
        self.register_buffer("std", torch.ones(in_features, dtype=torch.float32))
        self.net = nn.Sequential(
            nn.Linear(in_features, hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def set_norm(self, mean: np.ndarray, std: np.ndarray) -> None:
        self.mean.copy_(torch.as_tensor(mean, dtype=torch.float32, device=self.mean.device))
        self.std.copy_(torch.as_tensor(std, dtype=torch.float32, device=self.std.device))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        normed = (x - self.mean) / self.std
        return self.net(normed).squeeze(-1)


def _feed_zscore(values: np.ndarray, feed: np.ndarray) -> np.ndarray:
    """In-feed z-score in float64 (0 when feed std is 0), output as float32."""
    if len(values) == 0:
        return np.zeros(0, np.float32)
    df = pl.DataFrame({"feed_id": feed, "v": np.asarray(values, dtype=np.float64)})
    std = pl.col("v").std(ddof=0).over("feed_id")
    expr = pl.when(std > 0).then((pl.col("v") - pl.col("v").mean().over("feed_id")) / std).otherwise(0.0)
    return df.select(expr.cast(pl.Float32).alias("z"))["z"].to_numpy()


def _resolve_device(requested: str | None) -> torch.device:
    req = requested or "cuda"
    return torch.device(req if torch.cuda.is_available() or req == "cpu" else "cpu")


def _run_config(run_id: str) -> dict:
    path = run_dir(run_id) / "config.json"
    return json.loads(path.read_text()) if path.is_file() else {}


def _validate_frozen_run(run_id: str, train_from: str, meta_data: dict | None = None) -> dict:
    """Ensure frozen ranker never trained on or past `train_from`."""
    run_cfg = _run_config(run_id)
    data_cfg = dict(run_cfg.get("data") or meta_data or {})
    if run_cfg or meta_data:
        until = data_cfg.get("train_until")
        if until is None or until > train_from:
            raise ValueError(
                f"{run_id}: frozen ranker must have data.train_until <= {train_from!r}, got {until!r}"
            )
    return data_cfg


def _model_fingerprint(model_dir: Path) -> dict:
    files = {}
    for path in sorted(model_dir.iterdir()):
        if path.is_file() and path.suffix in (".pt", ".txt", ".json"):
            st = path.stat()
            files[path.name] = [st.st_size, st.st_mtime_ns]
    return files


def _cache_path(run_id: str, params: dict) -> tuple[Path, Path]:
    shards = "all" if not int(params["train_files"]) else f"n{int(params['train_files'])}"
    stem = (
        f"{run_id}__{params['train_from']}__{params['train_until']}"
        f"__{int(params['min_feed_size'])}_{int(params['max_feed_size'])}__{shards}"
    )
    folder = work_dir() / "residual_cache"
    return folder / f"{stem}.parquet", folder / f"{stem}.meta.json"


def _read_window_cache(cache_file: Path, meta_file: Path, fingerprint: dict) -> pl.DataFrame | None:
    if not cache_file.is_file() or not meta_file.is_file():
        return None
    try:
        meta = json.loads(meta_file.read_text())
    except (OSError, json.JSONDecodeError):
        return None
    if meta.get("fingerprint") != fingerprint:
        return None
    return pl.read_parquet(cache_file)


def _write_window_cache(frame: pl.DataFrame, cache_file: Path, meta_file: Path, fingerprint: dict) -> None:
    cache_file.parent.mkdir(parents=True, exist_ok=True)
    tmp_parquet = cache_file.with_suffix(".parquet.tmp")
    frame.write_parquet(tmp_parquet)
    os.replace(tmp_parquet, cache_file)
    tmp_meta = meta_file.with_suffix(".meta.json.tmp")
    tmp_meta.write_text(json.dumps({"fingerprint": fingerprint}, indent=1))
    os.replace(tmp_meta, meta_file)


def _score_solo_train_window(params: dict) -> pl.DataFrame:
    """Score long feeds in `[train_from, train_until)` with frozen `solo_run` (cached)."""
    solo_run = params["solo_run"]
    model_dir = run_dir(solo_run) / "model"
    meta = json.loads((model_dir / "model.json").read_text())
    if meta.get("type") == "nn_cv":
        raise ValueError(f"{solo_run}: residual solo_run must be a single pretrain checkpoint, not nn_cv")
    solo_data_cfg = _validate_frozen_run(solo_run, params["train_from"], meta.get("data"))
    fingerprint = _model_fingerprint(model_dir)
    cache_file, meta_file = _cache_path(solo_run, params)
    cached = _read_window_cache(cache_file, meta_file, fingerprint)
    if cached is not None:
        logger.info(f"residual: loaded cached solo window scores from {cache_file} ({cached.height:,} rows)")
        return cached

    model = build_model(meta["params"])
    model.load_state_dict(torch.load(model_dir / "model.pt", map_location="cpu", weights_only=True))
    dev = _resolve_device(params["device"])
    amp = dev.type == "cuda" and meta["params"].get("arch", "decoder") == "decoder"
    batch_feeds = int(meta.get("eval_batch_feeds", 128))
    files = impression_files("train")
    if int(params["train_files"]):
        files = files[: int(params["train_files"])]
    min_size, max_size = int(params["min_feed_size"]), int(params["max_feed_size"])
    date_expr = _date_filter({"train_from": params["train_from"], "train_until": params["train_until"]})
    size_expr = (pl.col("item_id").list.len() >= min_size) & (pl.col("item_id").list.len() <= max_size)
    columns = ["feed_id", "user_id", "timestamp", "user_embedding", *CANDIDATE, *HISTORY, "target"]

    model.to(dev)
    parts = []
    try:
        for path in files:
            feeds = pl.read_parquet(path, columns=columns).filter(date_expr & size_expr)
            if feeds.height == 0:
                continue
            block = _build_block(feeds, [path], "train", solo_data_cfg, meta.get("tabular_columns"), train_cap_t1=None)
            scores = score_block(model, block, batch_feeds, dev, amp, meta.get("attention_budget"))
            user_rep = np.repeat(feeds["user_id"].to_numpy(), block.sizes).astype(np.int32, copy=False)
            parts.append(
                block_frame(block)
                .select("feed_id", "item_id", "target")
                .with_columns(pl.Series("user_id", user_rep), pl.Series("score", scores))
            )
    finally:
        del model
        if dev.type == "cuda":
            torch.cuda.empty_cache()

    if not parts:
        raise ValueError(
            f"residual: no train feeds in [{params['train_from']}, {params['train_until']}) "
            f"with size in [{min_size}, {max_size}]"
        )
    out = pl.concat(parts)
    _write_window_cache(out, cache_file, meta_file, fingerprint)
    logger.info(f"residual: cached solo window scores to {cache_file} ({out.height:,} rows)")
    return out


def _tabular_extras(data_cfg: dict, train_from: str) -> tuple:
    """Resolve optional train-safe tabular joins for `secondary_run` scoring."""
    extra_versions = list(data_cfg.get("extra_feature_versions") or [])
    extra_dirs = [feature_dir(v, "train") for v in extra_versions]
    for version in extra_versions:
        first = covis_train_from(version) or gd1_train_from(version) or sid_train_from(version)
        if first is None:
            manifest_path = feature_dir(version, "train") / "_manifest.json"
            if manifest_path.exists():
                first = json.loads(manifest_path.read_text()).get("train_from")
        if first and train_from < first:
            raise ValueError(f"{version}: requires train_from >= {first}, got {train_from}")
    stats = None
    if data_cfg.get("item_stats"):
        until = data_cfg["item_stats_until"]
        if train_from < until:
            raise ValueError(f"item stats until {until}: residual train_from {train_from} must be >= {until}")
        stats = item_stats_table("until", until)
    user_cat = None
    if data_cfg.get("user_cat_stats"):
        until = data_cfg.get("user_cat_stats_until") or data_cfg["item_stats_until"]
        if train_from < until:
            raise ValueError(f"user_cat stats until {until}: residual train_from {train_from} must be >= {until}")
        user_cat = user_cat_stats_table("until", until)
    return extra_dirs, stats, user_cat


def _score_secondary_train_window(params: dict, target_feeds: set[int]) -> pl.DataFrame:
    """Score `target_feeds` on the train window with frozen `secondary_run` (cached)."""
    sec_run = params["secondary_run"]
    model_dir = run_dir(sec_run) / "model"
    sec_data_cfg = _validate_frozen_run(sec_run, params["train_from"])
    fingerprint = _model_fingerprint(model_dir)
    cache_file, meta_file = _cache_path(sec_run, params)
    cached = _read_window_cache(cache_file, meta_file, fingerprint)
    if cached is not None:
        logger.info(f"residual: loaded cached secondary window scores from {cache_file} ({cached.height:,} rows)")
        return cached

    model = load_model(model_dir)
    version = sec_data_cfg.get("feature_version", "v1")
    files = sorted(feature_dir(version, "train").glob("*.parquet"))
    if int(params["train_files"]):
        files = files[: int(params["train_files"])]
    if not files:
        raise FileNotFoundError(f"No cached features in {feature_dir(version, 'train')}")
    extra_dirs, stats, user_cat = _tabular_extras(sec_data_cfg, params["train_from"])
    dates = _date_filter({"train_from": params["train_from"], "train_until": params["train_until"]})
    feed_filter = sorted(target_feeds)
    predict_fn = pos_averaged(model.predict, model.features, sec_data_cfg)
    parts = []
    for path in files:
        frame = _load_shard(path, sec_data_cfg, stats, 0, 0, dates, None, extra_dirs, user_cat)
        frame = frame.filter(pl.col("feed_id").is_in(feed_filter))
        if frame.height == 0:
            continue
        missing = set(model.features) - set(frame.columns)
        if missing:
            raise ValueError(f"secondary_run {sec_run}: features missing in train: {sorted(missing)[:10]}")
        if sec_data_cfg.get("pos_feature", False):
            value = pos_inference_values(sec_data_cfg)[0]
            frame = frame.with_columns(pl.lit(value, dtype=pl.Int16).alias("pos"))
        X = frame.select(pl.col(model.features).cast(pl.Float32)).to_numpy()
        scores = np.asarray(predict_fn(X), dtype=np.float32)
        parts.append(frame.select("feed_id", "item_id").with_columns(pl.Series("score", scores)))

    if not parts:
        raise ValueError(f"secondary_run {sec_run}: no matching rows in train window")
    out = pl.concat(parts)
    _write_window_cache(out, cache_file, meta_file, fingerprint)
    logger.info(f"residual: cached secondary window scores to {cache_file} ({out.height:,} rows)")
    return out


def _extract_feed_history_features(
    cand_emb_idx: np.ndarray,
    hist_emb_idx: np.ndarray,
    table: np.ndarray,
    top_history: int,
    use_recency: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """Top-K cosine similarities (tie-broken by recency index), validity mask, and optional recencies."""
    m = len(cand_emb_idx)
    cos_out = np.zeros((m, top_history), dtype=np.float32)
    mask_out = np.zeros((m, top_history), dtype=np.float32)
    rec_out = np.zeros((m, top_history), dtype=np.float32) if use_recency else None

    hist_pos = np.flatnonzero(hist_emb_idx >= 0)
    cand_ok = cand_emb_idx >= 0
    if not len(hist_pos) or not cand_ok.any():
        return cos_out, mask_out, rec_out

    cand_vec = table[cand_emb_idx[cand_ok]].astype(np.float32)
    cand_norm = np.maximum(np.linalg.norm(cand_vec, axis=1), EPS)[:, None]
    cand_unit = cand_vec / cand_norm

    hist_vec = table[hist_emb_idx[hist_pos]].astype(np.float32)
    hist_norm = np.maximum(np.linalg.norm(hist_vec, axis=1), EPS)[:, None]
    hist_unit = hist_vec / hist_norm

    sim = cand_unit @ hist_unit.T
    k = min(top_history, len(hist_pos))
    # Stable sort on -sim breaks exact similarity ties by ascending hist_pos (most recent first).
    order = np.argsort(-sim, axis=1, kind="stable")[:, :k]
    cos_out[cand_ok, :k] = np.take_along_axis(sim, order, axis=1)
    mask_out[cand_ok, :k] = 1.0
    if rec_out is not None:
        rec_out[cand_ok, :k] = hist_pos[order].astype(np.float32) / float(MAX_HISTORY)
    return cos_out, mask_out, rec_out


def _extract_history_features_for_split(
    split: str,
    target_feeds: set[int],
    top_history: int,
    use_recency: bool,
    *,
    item_filter: dict[int, set[int]] | None = None,
    max_shards: int = 0,
) -> pl.DataFrame:
    """Extract top-K cosine/mask/(recency) features for selected feeds (and optionally selected items)."""
    if not target_feeds:
        schema = {"feed_id": pl.Int32, "item_id": pl.Int32}
        for prefix in ("cos_", "mask_"):
            for i in range(top_history):
                schema[f"{prefix}{i}"] = pl.Float32
        if use_recency:
            for i in range(top_history):
                schema[f"recency_{i}"] = pl.Float32
        return pl.DataFrame(schema=schema)

    table = load_embeddings(split)
    files = impression_files(split)
    if max_shards:
        files = files[:max_shards]
    feed_list = sorted(target_feeds)
    cols = ["feed_id", "item_id", "item_id__embedding_idx", "history__item_id__embedding_idx"]
    parts = []
    for path in files:
        feeds = pl.read_parquet(path, columns=cols).filter(pl.col("feed_id").is_in(feed_list))
        if feeds.height == 0:
            continue
        feed_ids_out, item_ids_out, cos_list, mask_list, rec_list = [], [], [], [], []
        for row in feeds.iter_rows(named=True):
            fid = int(row["feed_id"])
            c_items = np.asarray(row["item_id"], dtype=np.int32)
            c_idx = np.asarray(row["item_id__embedding_idx"], dtype=np.int64)
            if item_filter is not None:
                wanted = item_filter.get(fid)
                if not wanted:
                    continue
                keep = np.isin(c_items, list(wanted))
                if not keep.any():
                    continue
                c_items = c_items[keep]
                c_idx = c_idx[keep]
            h_idx = np.asarray(row["history__item_id__embedding_idx"], dtype=np.int64)
            cos, mask, rec = _extract_feed_history_features(c_idx, h_idx, table, top_history, use_recency)
            feed_ids_out.append(np.full(len(c_items), fid, dtype=np.int32))
            item_ids_out.append(c_items)
            cos_list.append(cos)
            mask_list.append(mask)
            if rec is not None:
                rec_list.append(rec)
        if not feed_ids_out:
            continue
        data = {
            "feed_id": np.concatenate(feed_ids_out),
            "item_id": np.concatenate(item_ids_out),
        }
        cos_all = np.vstack(cos_list)
        mask_all = np.vstack(mask_list)
        for i in range(top_history):
            data[f"cos_{i}"] = cos_all[:, i]
        for i in range(top_history):
            data[f"mask_{i}"] = mask_all[:, i]
        if use_recency:
            rec_all = np.vstack(rec_list)
            for i in range(top_history):
                data[f"recency_{i}"] = rec_all[:, i]
        parts.append(pl.DataFrame(data))

    if not parts:
        raise ValueError(f"residual: no matching feeds found while extracting history features in {split}")
    return pl.concat(parts)


def _compute_rank_gap(frame: pl.DataFrame, solo_col: str, sec_col: str) -> pl.Series:
    """Normalized in-feed rank gap: positive when secondary ranker puts item higher than Solo."""
    size = pl.len().over("feed_id")
    r_solo = pl.col(solo_col).rank("average", descending=True).over("feed_id")
    r_sec = pl.col(sec_col).rank("average", descending=True).over("feed_id")
    expr = pl.when(size > 1).then((r_solo - r_sec) / (size - 1)).otherwise(0.0).cast(pl.Float32)
    return frame.select(expr.alias("rank_gap"))["rank_gap"]


def _build_error_pairs(
    window_df: pl.DataFrame,
    params: dict,
    secondary_df: pl.DataFrame | None = None,
) -> dict:
    """Select missed-positive error pairs and assemble unique item feature matrix."""
    pos_min_rank = int(params["positive_min_rank"])
    neg_per_pos = int(params["negatives_per_positive"])
    top_history = int(params["top_history"])
    use_recency = bool(params["use_recency"])
    has_secondary = secondary_df is not None

    df = window_df.sort(["feed_id", "score", "item_id"], descending=[False, True, False])
    df = df.with_columns(
        pl.Series("solo_z", _feed_zscore(df["score"].to_numpy(), df["feed_id"].to_numpy())),
        pl.int_range(1, pl.len() + 1).over("feed_id").alias("solo_rank"),
    )
    if secondary_df is not None:
        sec = secondary_df.select("feed_id", "item_id", pl.col("score").cast(pl.Float64).alias("sec_score"))
        df = df.join(sec, on=["feed_id", "item_id"], how="left", validate="1:1", maintain_order="left")
        if df["sec_score"].null_count():
            raise ValueError(f"secondary_run {params['secondary_run']}: missing scores on train window")
        df = df.with_columns(_compute_rank_gap(df, "score", "sec_score"))

    # Keep only feeds with >=1 missed positive and >=1 negative.
    feed_flags = df.group_by("feed_id").agg(
        ((pl.col("target") == 1) & (pl.col("solo_rank") >= pos_min_rank)).any().alias("has_miss"),
        (pl.col("target") == 0).any().alias("has_neg"),
    )
    eligible = feed_flags.filter(pl.col("has_miss") & pl.col("has_neg"))["feed_id"].to_list()
    df = df.filter(pl.col("feed_id").is_in(eligible))
    if df.height == 0:
        raise ValueError("residual: no missed-positive error pairs found in the train window")

    feeds_arr = df["feed_id"].to_numpy()
    users_arr = df["user_id"].to_numpy()
    items_arr = df["item_id"].to_numpy()
    targets_arr = df["target"].to_numpy()
    ranks_arr = df["solo_rank"].to_numpy()
    starts = np.r_[0, np.flatnonzero(feeds_arr[1:] != feeds_arr[:-1]) + 1]
    ends = np.r_[starts[1:], len(feeds_arr)]

    pos_keys, neg_keys, pair_feeds, pair_users = [], [], [], []
    item_filter: dict[int, set[int]] = {}
    selected_mask = np.zeros(len(feeds_arr), dtype=bool)
    for start, end in zip(starts, ends):
        fid = int(feeds_arr[start])
        uid = int(users_arr[start])
        t = targets_arr[start:end]
        r = ranks_arr[start:end]
        it = items_arr[start:end]
        missed = np.flatnonzero((t == 1) & (r >= pos_min_rank))
        neg_all = np.flatnonzero(t == 0)
        picked_local: set[int] = set()
        for p in missed:
            above = neg_all[r[neg_all] < r[p]]
            if not len(above):
                continue
            chosen = above[:neg_per_pos]
            picked_local.add(int(p))
            for n in chosen:
                picked_local.add(int(n))
                pos_keys.append((fid, int(it[p])))
                neg_keys.append((fid, int(it[n])))
                pair_feeds.append(fid)
                pair_users.append(uid)
        if picked_local:
            idx_list = list(picked_local)
            selected_mask[start + np.asarray(idx_list, dtype=np.int64)] = True
            item_filter[fid] = {int(it[i]) for i in idx_list}

    if not pos_keys:
        raise ValueError("residual: no valid (missed positive, higher negative) pairs constructed")

    keep_cols = ["feed_id", "user_id", "item_id", "solo_z", *(["rank_gap"] if has_secondary else [])]
    items_df = df.filter(pl.Series(selected_mask)).select(keep_cols)
    hist_df = _extract_history_features_for_split(
        "train",
        set(item_filter),
        top_history,
        use_recency,
        item_filter=item_filter,
        max_shards=int(params["train_files"]),
    )
    items_df = items_df.join(hist_df, on=["feed_id", "item_id"], how="left", validate="1:1", maintain_order="left")
    feature_names = residual_feature_names(top_history, use_recency, has_secondary)
    if items_df.select(pl.col(feature_names).null_count()).sum_horizontal().item() != 0:
        raise ValueError("residual: missing extracted history features for selected error pairs")

    items_df = items_df.with_row_index("_idx")
    key_to_idx = {
        (int(f), int(it)): int(idx)
        for f, it, idx in zip(items_df["feed_id"].to_list(), items_df["item_id"].to_list(), items_df["_idx"].to_list())
    }
    pos_idx = np.asarray([key_to_idx[k] for k in pos_keys], dtype=np.int64)
    neg_idx = np.asarray([key_to_idx[k] for k in neg_keys], dtype=np.int64)

    return {
        "X_items": items_df.select(pl.col(feature_names).cast(pl.Float32)).to_numpy(),
        "solo_z_items": items_df["solo_z"].to_numpy().astype(np.float32, copy=False),
        "item_users": items_df["user_id"].to_numpy(),
        "pos_idx": pos_idx,
        "neg_idx": neg_idx,
        "pair_feed_id": np.asarray(pair_feeds, dtype=np.int32),
        "pair_user_id": np.asarray(pair_users, dtype=np.int32),
        "feature_names": feature_names,
        "n_pair_feeds": len(item_filter),
        "n_window_feeds": int(window_df["feed_id"].n_unique()),
        "n_pairs": len(pos_idx),
        "n_items": items_df.height,
    }


def _pairwise_loss(
    model: ResidualMLP,
    X: torch.Tensor,
    solo_z: torch.Tensor,
    pos_idx: torch.Tensor,
    neg_idx: torch.Tensor,
    batch_size: int,
) -> float:
    model.eval()
    total_loss = 0.0
    n = len(pos_idx)
    if n == 0:
        return 0.0
    with torch.inference_mode():
        for start in range(0, n, batch_size):
            p = pos_idx[start:start + batch_size]
            q = neg_idx[start:start + batch_size]
            logit = (solo_z[p] + model(X[p])) - (solo_z[q] + model(X[q]))
            loss = F.binary_cross_entropy_with_logits(logit, torch.ones_like(logit), reduction="sum")
            total_loss += float(loss.item())
    return total_loss / n


def _train_fold_models(dataset: dict, params: dict, seed: int) -> tuple[list[dict], list[dict]]:
    """Train 5 user-level folds of `ResidualMLP` with held-out pairwise BCE early stopping."""
    folds = int(params["fold_count"])
    fold_seed = int(params["fold_seed"])
    pair_fold = user_folds(dataset["pair_user_id"], folds, fold_seed)
    item_fold = user_folds(dataset["item_users"], folds, fold_seed)

    dev = _resolve_device(params["device"])
    X_t = torch.as_tensor(np.array(dataset["X_items"], dtype=np.float32, copy=True), dtype=torch.float32, device=dev)
    solo_t = torch.as_tensor(np.array(dataset["solo_z_items"], dtype=np.float32, copy=True), dtype=torch.float32, device=dev)
    pos_all = dataset["pos_idx"]
    neg_all = dataset["neg_idx"]
    in_dim = len(dataset["feature_names"])
    batch_size = int(params["batch_size"])
    epochs = int(params["epochs"])
    patience = int(params["patience"])

    checkpoints, summaries = [], []
    for k in range(folds):
        train_pair_mask = pair_fold != k
        val_pair_mask = pair_fold == k
        train_item_mask = item_fold != k
        if not train_pair_mask.any():
            raise ValueError(f"residual fold {k}: empty training split")

        tr_X = dataset["X_items"][train_item_mask]
        mean = tr_X.mean(axis=0)
        std = tr_X.std(axis=0)
        std = np.where(std > 1e-6, std, 1.0).astype(np.float32)

        torch.manual_seed(seed + k)
        model = ResidualMLP(in_dim, int(params["hidden_dim"]), float(params["dropout"])).to(dev)
        model.set_norm(mean, std)
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=float(params["lr"]), weight_decay=float(params["weight_decay"])
        )

        tr_pos = torch.as_tensor(pos_all[train_pair_mask], dtype=torch.long, device=dev)
        tr_neg = torch.as_tensor(neg_all[train_pair_mask], dtype=torch.long, device=dev)
        va_pos = torch.as_tensor(pos_all[val_pair_mask], dtype=torch.long, device=dev)
        va_neg = torch.as_tensor(neg_all[val_pair_mask], dtype=torch.long, device=dev)

        has_val = len(va_pos) > 0
        base_loss = _pairwise_loss(model, X_t, solo_t, va_pos, va_neg, batch_size) if has_val else 0.0
        best_loss = base_loss
        best_epoch = 0
        best_state = copy.deepcopy({name: t.detach().cpu() for name, t in model.state_dict().items()})
        stale = 0
        rng = np.random.default_rng(seed + 100 + k)

        for epoch in range(1, epochs + 1):
            model.train()
            order = torch.as_tensor(rng.permutation(len(tr_pos)), dtype=torch.long, device=dev)
            for start in range(0, len(order), batch_size):
                idx = order[start:start + batch_size]
                p, q = tr_pos[idx], tr_neg[idx]
                optimizer.zero_grad(set_to_none=True)
                logit = (solo_t[p] + model(X_t[p])) - (solo_t[q] + model(X_t[q]))
                loss = F.binary_cross_entropy_with_logits(logit, torch.ones_like(logit))
                loss.backward()
                optimizer.step()

            if has_val:
                val_loss = _pairwise_loss(model, X_t, solo_t, va_pos, va_neg, batch_size)
                if val_loss < best_loss:
                    best_loss = val_loss
                    best_epoch = epoch
                    best_state = copy.deepcopy({name: t.detach().cpu() for name, t in model.state_dict().items()})
                    stale = 0
                else:
                    stale += 1
                    if patience and stale >= patience:
                        break
            else:
                best_epoch = epoch
                best_state = copy.deepcopy({name: t.detach().cpu() for name, t in model.state_dict().items()})

        checkpoints.append({"state_dict": best_state})
        summaries.append({
            "fold": k,
            "train_pairs": int(train_pair_mask.sum()),
            "val_pairs": int(val_pair_mask.sum()),
            "base_val_loss": round(float(base_loss), 6),
            "best_val_loss": round(float(best_loss), 6),
            "best_epoch": int(best_epoch),
        })
        logger.info(
            f"residual fold {k}: train={summaries[-1]['train_pairs']:,} val={summaries[-1]['val_pairs']:,} "
            f"loss {base_loss:.5f} -> {best_loss:.5f} @epoch {best_epoch}"
        )

    return checkpoints, summaries


def _score_nn_long_feeds(solo_run: str, split: str, min_size: int, max_size: int, device: str) -> pl.DataFrame:
    model_dir = run_dir(solo_run) / "model"
    meta = json.loads((model_dir / "model.json").read_text())
    if meta.get("type") == "nn_cv":
        return predict_nn(model_dir, split, device=device, oof=False)

    model = build_model(meta["params"])
    model.load_state_dict(torch.load(model_dir / "model.pt", map_location="cpu", weights_only=True))
    dev = _resolve_device(device)
    amp = dev.type == "cuda" and meta["params"].get("arch", "decoder") == "decoder"
    batch_feeds = int(meta.get("eval_batch_feeds", 128))
    solo_data_cfg = meta.get("data") or {}
    size_expr = (pl.col("item_id").list.len() >= min_size) & (pl.col("item_id").list.len() <= max_size)
    columns = ["feed_id", "user_embedding", *CANDIDATE, *HISTORY] + (["target"] if split != "test" else [])
    model.to(dev)
    parts = []
    try:
        for path in impression_files(split):
            feeds = pl.read_parquet(path, columns=columns).filter(size_expr)
            if feeds.height == 0:
                continue
            block = _build_block(feeds, [path], split, solo_data_cfg, meta.get("tabular_columns"), train_cap_t1=None)
            scores = score_block(model, block, batch_feeds, dev, amp, meta.get("attention_budget"))
            parts.append(block_frame(block).select("feed_id", "item_id").with_columns(pl.Series("score", scores)))
    finally:
        del model
        if dev.type == "cuda":
            torch.cuda.empty_cache()

    if not parts:
        return pl.DataFrame(schema={"feed_id": pl.Int32, "item_id": pl.Int32, "score": pl.Float32})
    return pl.concat(parts)


def _load_or_score_solo_split(
    solo_run: str,
    split: str,
    long_keys: pl.DataFrame,
    min_size: int,
    max_size: int,
    device: str,
    pred_name: str | None = None,
) -> pl.DataFrame:
    if pred_name:
        aged_path = run_dir(solo_run) / pred_name
        if aged_path.is_file():
            df = pl.read_parquet(aged_path, columns=["feed_id", "item_id", "score"])
            joined = long_keys.join(df, on=["feed_id", "item_id"], how="left", validate="1:1", maintain_order="left")
            if joined["score"].null_count():
                raise ValueError(f"{solo_run}: missing scores in {pred_name} for {split} long feeds")
            return joined
    path = run_dir(solo_run) / f"{split}_pred.parquet"
    if path.is_file():
        df = pl.read_parquet(path, columns=["feed_id", "item_id", "score"])
    else:
        df = _score_nn_long_feeds(solo_run, split, min_size, max_size, device)
    joined = long_keys.join(df, on=["feed_id", "item_id"], how="left", validate="1:1", maintain_order="left")
    if joined["score"].null_count():
        raise ValueError(f"{solo_run}: missing scores for {split} long feeds")
    return joined


def _load_or_score_secondary_split(
    sec_run: str,
    split: str,
    long_keys: pl.DataFrame,
    pred_name: str | None = None,
) -> pl.DataFrame:
    sec_cfg = _run_config(sec_run)
    sec_data = sec_cfg.get("data") or {}
    if pred_name:
        aged_path = run_dir(sec_run) / pred_name
        if aged_path.is_file():
            df = pl.read_parquet(aged_path, columns=["feed_id", "item_id", "score"])
            joined = long_keys.join(df, on=["feed_id", "item_id"], how="left", validate="1:1", maintain_order="left")
            if joined["score"].null_count():
                raise ValueError(f"{sec_run}: missing scores in {pred_name} for {split} long feeds")
            return joined
        uses_aged_inputs = bool(
            sec_data.get("item_stats") or sec_data.get("user_cat_stats") or sec_data.get("extra_feature_versions")
        )
        if uses_aged_inputs:
            raise FileNotFoundError(f"{aged_path}: generate aged predictions for {sec_run} first")
    path = run_dir(sec_run) / f"{split}_pred.parquet"
    if path.is_file():
        df = pl.read_parquet(path, columns=["feed_id", "item_id", "score"])
    else:
        df = predict_split(run_dir(sec_run) / "model", split, sec_data)
    joined = long_keys.join(df, on=["feed_id", "item_id"], how="left", validate="1:1", maintain_order="left")
    if joined["score"].null_count():
        raise ValueError(f"{sec_run}: missing scores for {split} long feeds")
    return joined


def _load_stage2_split(stage2_run: str, split: str, pred_name: str | None) -> pl.DataFrame:
    filename = pred_name or f"{split}_pred.parquet"
    path = run_dir(stage2_run) / filename
    if not path.is_file():
        tool = "predict" if split == "test" else "train"
        raise FileNotFoundError(f"{path}: run tools/{tool}.py for {stage2_run} first")
    return pl.read_parquet(path, columns=["feed_id", "item_id", "score"])


def _compute_long_residual(
    split: str,
    params: dict,
    checkpoints: list[dict],
    feature_names: list[str],
    *,
    pred_name: str | None = None,
    device: str | None = None,
) -> pl.DataFrame:
    """Compute averaged 5-fold raw MLP residual scores for all `[min_feed_size, max_feed_size]` feeds."""
    min_size, max_size = int(params["min_feed_size"]), int(params["max_feed_size"])
    top_history = int(params["top_history"])
    use_recency = bool(params["use_recency"])
    sec_run = params.get("secondary_run")
    dev_str = device or params["device"]

    long_keys = (
        scan_split(split)
        .select("feed_id", "item_id")
        .filter((pl.col("item_id").list.len() >= min_size) & (pl.col("item_id").list.len() <= max_size))
        .explode("item_id")
        .collect()
    )
    if long_keys.height == 0:
        return pl.DataFrame(schema={"feed_id": pl.Int32, "item_id": pl.Int32, "residual": pl.Float32})

    solo_df = _load_or_score_solo_split(params["solo_run"], split, long_keys, min_size, max_size, dev_str, pred_name)
    feat_df = solo_df.with_columns(
        pl.Series("solo_z", _feed_zscore(solo_df["score"].to_numpy(), solo_df["feed_id"].to_numpy()))
    )
    if sec_run:
        sec_df = _load_or_score_secondary_split(sec_run, split, long_keys, pred_name).rename({"score": "sec_score"})
        feat_df = feat_df.join(sec_df, on=["feed_id", "item_id"], how="left", validate="1:1", maintain_order="left")
        feat_df = feat_df.with_columns(_compute_rank_gap(feat_df, "score", "sec_score"))

    long_feed_set = set(long_keys["feed_id"].unique().to_list())
    hist_df = _extract_history_features_for_split(split, long_feed_set, top_history, use_recency)
    feat_df = feat_df.join(hist_df, on=["feed_id", "item_id"], how="left", validate="1:1", maintain_order="left")
    if feat_df.select(pl.col(feature_names).null_count()).sum_horizontal().item() != 0:
        raise ValueError(f"residual: missing features for {split} long feeds")

    X = feat_df.select(pl.col(feature_names).cast(pl.Float32)).to_numpy()
    dev = _resolve_device(dev_str)
    in_dim = len(feature_names)
    total = np.zeros(len(X), dtype=np.float64)
    batch = 65536
    with torch.inference_mode():
        for ckpt in checkpoints:
            model = ResidualMLP(in_dim, int(params["hidden_dim"]), float(params["dropout"])).to(dev)
            model.load_state_dict(ckpt["state_dict"])
            model.eval()
            preds = []
            for start in range(0, len(X), batch):
                xb = torch.as_tensor(X[start:start + batch], dtype=torch.float32, device=dev)
                preds.append(model(xb).float().cpu().numpy())
            total += np.concatenate(preds)
            del model
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    mean_residual = (total / len(checkpoints)).astype(np.float32)
    return feat_df.select("feed_id", "item_id").with_columns(pl.Series("residual", mean_residual))


def _overlay_stage2(
    keys: pl.DataFrame,
    stage2_df: pl.DataFrame,
    residual_df: pl.DataFrame,
    min_size: int,
    max_size: int,
    weight: float,
) -> pl.DataFrame:
    """Combine `stage2` with residual correction on `[min_size, max_size]` feeds; preserve others."""
    if stage2_df.height != keys.height:
        raise ValueError(f"stage2 predictions cover {stage2_df.height} of {keys.height} rows")
    frame = (
        keys.select("feed_id", "item_id")
        .join(
            stage2_df.select("feed_id", "item_id", pl.col("score").cast(pl.Float64).alias("stage2")),
            on=["feed_id", "item_id"],
            how="left",
            validate="1:1",
            maintain_order="left",
        )
        .join(residual_df, on=["feed_id", "item_id"], how="left", validate="1:1", maintain_order="left")
    )
    if not frame["stage2"].is_finite().fill_null(False).all():
        raise ValueError("stage2 predictions have missing or non-finite values")
    frame = frame.with_columns(pl.len().over("feed_id").alias("_size"))
    is_long = (pl.col("_size") >= min_size) & (pl.col("_size") <= max_size)
    if frame.filter(is_long & pl.col("residual").is_null()).height:
        raise ValueError("residual predictions missing for long feeds")

    feed = frame["feed_id"].to_numpy()
    stage_z = _feed_zscore(frame["stage2"].to_numpy(), feed)
    res_raw = frame["residual"].fill_null(0.0).to_numpy()
    res_z = _feed_zscore(res_raw, feed)
    long_mask = ((frame["_size"] >= min_size) & (frame["_size"] <= max_size)).to_numpy()
    combined = np.where(long_mask, stage_z + float(weight) * res_z, frame["stage2"].to_numpy()).astype(np.float32)
    return frame.select("feed_id", "item_id").with_columns(pl.Series("score", combined))


def train_residual(cfg: Config) -> dict:
    """Train 5-fold residual error correction MLP and score val (+ val_aged if base exists)."""
    params = residual_config(cfg)
    out, sink, seed = prepare_run(cfg)
    started = time.time()

    solo_window = _score_solo_train_window(params)
    sec_window = None
    if params.get("secondary_run"):
        target_feeds = set(solo_window["feed_id"].unique().to_list())
        sec_window = _score_secondary_train_window(params, target_feeds)

    dataset = _build_error_pairs(solo_window, params, sec_window)
    del solo_window, sec_window
    logger.info(
        f"residual pairs: {dataset['n_pairs']:,} pairs across {dataset['n_pair_feeds']:,}/"
        f"{dataset['n_window_feeds']:,} feeds, {dataset['n_items']:,} items, "
        f"{len(dataset['feature_names'])} features"
    )
    checkpoints, fold_summaries = _train_fold_models(dataset, params, seed)
    feature_names = dataset["feature_names"]
    train_info = {
        "rows": int(dataset["n_pairs"]),
        "feeds": int(dataset["n_pair_feeds"]),
        "items": int(dataset["n_items"]),
        "window_feeds": int(dataset["n_window_feeds"]),
        "folds": fold_summaries,
        "solo_run": params["solo_run"],
        "stage2_run": params["stage2_run"],
        "secondary_run": params.get("secondary_run"),
        "residual_weight": float(params["residual_weight"]),
    }
    del dataset

    val_lazy = scan_split("val")
    hist_col = "history__item_id" if "history__item_id" in val_lazy.collect_schema() else "history__item_id__embedding_idx"
    val_frame = (
        val_lazy
        .select("feed_id", "item_id", "target", pl.col(hist_col).list.len().cast(pl.Int32).alias("hist_len"))
        .explode("item_id", "target")
        .collect()
        .sort("feed_id", maintain_order=True)
    )
    stage2_val = _load_stage2_split(params["stage2_run"], "val", None)
    residual_val = _compute_long_residual("val", params, checkpoints, feature_names)
    val_scores = _overlay_stage2(
        val_frame, stage2_val, residual_val,
        int(params["min_feed_size"]), int(params["max_feed_size"]), float(params["residual_weight"]),
    )

    hooks = [HOOKS.build(h) for h in (cfg.get("hooks") if "hooks" in cfg else [{"type": "logger"}])]
    runner = Runner(cfg, out, None, val_frame["target"].to_numpy(), val_frame["feed_id"].to_numpy(), hooks)
    for hook in runner.hooks:
        hook.before_run(runner)
    runner.evaluate(0, lambda _: val_scores["score"].to_numpy())

    aged_name = params["aged_pred_name"]
    stage2_aged_path = run_dir(params["stage2_run"]) / aged_name
    if stage2_aged_path.is_file():
        stage2_aged = pl.read_parquet(stage2_aged_path, columns=["feed_id", "item_id", "score"])
        if params.get("secondary_run") or (run_dir(params["solo_run"]) / aged_name).is_file():
            res_aged = _compute_long_residual("val", params, checkpoints, feature_names, pred_name=aged_name)
        else:
            res_aged = residual_val
        aged_scores = _overlay_stage2(
            val_frame, stage2_aged, res_aged,
            int(params["min_feed_size"]), int(params["max_feed_size"]), float(params["residual_weight"]),
        )
        aged_scores.write_parquet(out / aged_name)
        logger.info(f"residual: wrote {out / aged_name}")

    def save(folder: Path) -> None:
        folder.mkdir(parents=True, exist_ok=True)
        for k, ckpt in enumerate(checkpoints):
            torch.save(ckpt["state_dict"], folder / f"fold_{k}.pt")
        meta = {
            "type": "residual",
            "params": {k: v for k, v in params.items() if k != "device"},
            "features": feature_names,
            "fold_summaries": fold_summaries,
        }
        (folder / "model.json").write_text(json.dumps(meta, indent=1))

    mean_epoch = round(sum(f["best_epoch"] for f in fold_summaries) / len(fold_summaries))
    runner.best["step"] = mean_epoch
    finish(cfg, out, runner, val_frame, train_info, len(feature_names), time.time() - started, save, None)
    logger.remove(sink)
    return runner.results


def predict_residual(
    model_dir: Path,
    split: str,
    *,
    pred_name: str | None = None,
    device: str | None = None,
) -> pl.DataFrame:
    """Score `split` by combining saved 5-fold residual MLP with `stage2_run` predictions."""
    model_dir = Path(model_dir)
    meta = json.loads((model_dir / "model.json").read_text())
    if meta.get("type") != "residual":
        raise ValueError(f"{model_dir}: not a residual model")
    params = {**DEFAULTS, **meta["params"]}
    feature_names = list(meta["features"])
    folds = int(params["fold_count"])
    checkpoints = [
        {"state_dict": torch.load(model_dir / f"fold_{k}.pt", map_location="cpu", weights_only=True)}
        for k in range(folds)
    ]

    keys = scan_split(split).select("feed_id", "item_id").explode("item_id").collect()
    stage2_df = _load_stage2_split(params["stage2_run"], split, pred_name)
    residual_df = _compute_long_residual(split, params, checkpoints, feature_names, pred_name=pred_name, device=device)
    return _overlay_stage2(
        keys, stage2_df, residual_df,
        int(params["min_feed_size"]), int(params["max_feed_size"]), float(params["residual_weight"]),
    )
