"""Training the neural ranker (config key `nn`, H-006).

Streaming over raw train shards: DataLoader workers each read a shard (models/nn data), drop feeds
without positives, shuffle feeds and yield padded batches. Every `eval_every` optimiser steps the
full val is scored by `Runner.evaluate`. Decoder, FeedGraph and Decoupled select the best step
(with EMA when enabled for full-feed architectures); Mono saves the last EMA. Results, slices,
bootstrap against the baseline and the README block come from `runner.finish`.
"""
import copy
import json
import os
import time
from pathlib import Path

import numpy as np
import polars as pl
import torch
from loguru import logger
from torch.nn import functional as F
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn
from torch.utils.data import DataLoader, IterableDataset, get_worker_info

from .. import losses as _losses  # noqa: F401  (registers losses)
from ..core.config import Config
from ..core.paths import run_dir
from ..core.registry import HOOKS, LOSSES
from ..loaders.reader import impression_files
from ..metrics import ndcg
from ..nn.components import N_NUMERIC_FEATURES, feed_numeric_values, normalize_pointwise_mode
from ..nn.data import (CANDIDATE, COLLAB_COLUMNS, HISTORY, FeedBlock, collate, feed_batches,
                       read_feeds, select_feeds, validate_tabular_config)
from ..nn.decoupled import DecoupledTransformerRanker
from ..nn.feed_graph import FeedGraphRanker
from ..nn.model import NNRanker
from ..nn.mono_transformer import MonoTransformerRanker
from ..nn.solo_transformer import SoloTransformerRanker
from .runner import Runner, finish, prepare_run

SHARED_DEFAULTS = dict(
    arch="decoder", width=128, layers=2, heads=4, dropout=0.1, candidate_attention=True,
    loss="listwise_softmax", pointwise=False,
    multitask=False, prob_weight=0.1,
    modality_dropout=0.0, modality_dropout_end=None, modality_dropout_decay_frac=0.5,
    tabular_norm="none", init_weights=None,
    lr=1e-3, weight_decay=1e-4, warmup=500, max_steps=30000, eval_every=1000, batch_feeds=64,
    eval_batch_feeds=128, neg_per_feed=0, train_files=0, workers=4, prefetch_factor=2,
    device="cuda", amp=True, grad_clip=1.0, train_cap_t1=None, save_every=10000,
    resume_from=None, backbone_lr_mult=1.0, buffer_feeds=None,
)
MONO_ONLY_DEFAULTS = dict(
    history_sees_candidates=False, history_attention=True, use_tabular=False,
    tabular_columns=None, attention_budget=None, numeric="ple16", ema=0.9995, betas=(0.9, 0.98),
)
GRAPH_ONLY_DEFAULTS = dict(
    typed_edge_bias=False, modern_block=False, fix_init=False,
    collab_row_dropout=0.0, use_numeric_ple=False,
    history_node_dropout=0.0, graph_edge_dropout=0.0, graph_cat_dropout=0.0,
    history_window=None, history_self_attention=True, cat_to_history=True,
)
DECOUPLED_ONLY_DEFAULTS = dict(
    enc_layers=2, cross_layers=2, set_layers=2,
    pair_metrics=4, pair_proj_dim=48, pair_gates=4, disentangled_tabular=False,
)
SOLO_ONLY_DEFAULTS = dict(
    num_intents=12, hybrid_hstu=False, hstu_min_denom=1.0,
    empty_hist_prob=0.04, hist_event_dropout=0.10, use_pos_tower=False,
    val_cv_folds=0, val_cv_epochs=2, val_cv_seed=0,
)
COLLAB_STREAM_DEFAULTS = dict(
    cf_dropout=0.35, it_dropout=0.20, gd1_dropout=0.25,
    nonzero_cf_coverage=False, mask_cf_on_empty_hist=False, aux_content_weight=0.2,
)
COLLAB_ENCODER_KEYS = tuple(key for key in COLLAB_STREAM_DEFAULTS if key != "aux_content_weight")
DEFAULTS = {
    **SHARED_DEFAULTS,
    **MONO_ONLY_DEFAULTS,
    **GRAPH_ONLY_DEFAULTS,
    **DECOUPLED_ONLY_DEFAULTS,
    **SOLO_ONLY_DEFAULTS,
    **COLLAB_STREAM_DEFAULTS,
}

MODEL_KEYS = ("width", "layers", "heads", "dropout", "candidate_attention", "multitask")
MONO_KEYS = ("width", "layers", "heads", "dropout", "history_sees_candidates",
             "history_attention", "candidate_attention")
GRAPH_KEYS = (
    "width", "layers", "heads", "dropout", "pointwise", "candidate_attention",
    "tabular_features", "tabular_norm", "typed_edge_bias", "modern_block",
    "fix_init", "collab_row_dropout", "use_numeric_ple", "numeric_bins",
    "history_node_dropout", "graph_edge_dropout", "graph_cat_dropout",
    "history_window", "history_self_attention", "cat_to_history",
)
DECOUPLED_KEYS = (
    "width", "heads", "dropout", "candidate_attention",
    "enc_layers", "cross_layers", "set_layers",
    "pair_metrics", "pair_proj_dim", "pair_gates",
    "tabular_features", "tabular_norm", "collab_row_dropout",
    "use_numeric_ple", "numeric_bins", "disentangled_tabular", "tabular_columns",
    *COLLAB_ENCODER_KEYS,
)
SOLO_KEYS = (
    "width", "heads", "dropout",
    "enc_layers", "cross_layers", "set_layers",
    "num_intents", "pair_metrics", "pair_proj_dim", "pair_gates",
    "hybrid_hstu", "hstu_min_denom", "candidate_attention", "use_numeric_ple", "numeric_bins",
    "tabular_columns", "cf_dropout", "it_dropout", "gd1_dropout",
    "empty_hist_prob", "hist_event_dropout",
    "nonzero_cf_coverage", "mask_cf_on_empty_hist", "use_pos_tower",
)

GRAPH_DEFAULTS = dict(
    width=128, layers=3, heads=4, dropout=0.1, pointwise=False,
    tabular_norm="none", attention_budget=1_000_000, ema=0.9995, betas=(0.9, 0.98),
    **GRAPH_ONLY_DEFAULTS,
)
MONO_DEFAULTS = dict(
    width=192, layers=4, heads=8, lr=5e-4, weight_decay=0.05, warmup=3000,
    attention_budget=1_000_000,
)
DECOUPLED_DEFAULTS = dict(
    width=192, layers=2, heads=6, dropout=0.1,
    tabular_norm="log1p", attention_budget=1_000_000,
    lr=5e-4, weight_decay=0.05, warmup=2000,
    ema=0.9995, betas=(0.9, 0.98),
    collab_row_dropout=0.0, use_numeric_ple=True,
    **DECOUPLED_ONLY_DEFAULTS,
)
SOLO_DEFAULTS = dict(
    width=256, heads=8, dropout=0.1,
    enc_layers=2, cross_layers=2, set_layers=3,
    num_intents=12, pair_metrics=4, pair_proj_dim=48, pair_gates=4,
    hybrid_hstu=False, hstu_min_denom=1.0, candidate_attention=True, use_numeric_ple=True,
    empty_hist_prob=0.04, hist_event_dropout=0.10,
    backbone_lr_mult=1.0,
    lr=5e-4, weight_decay=0.05, warmup=2000,
    ema=0.9995, betas=(0.9, 0.98), attention_budget=1_500_000,
)
MONO_TABULAR_COLUMNS = (*COLLAB_COLUMNS, "cf_sum_dm", "cf_sum_rk", "cf_max_dm", "cf_max_rk")
N_INPUTS = len(CANDIDATE) - 1 + 1 + len(HISTORY)  # candidate fields without item_id, user embedding, history


def _validate_collab_and_ema(params: dict) -> None:
    if params["ema"] is not None and not 0 <= params["ema"] < 1:
        raise ValueError("nn.ema must be in [0, 1)")
    if params["tabular_norm"] not in ("none", "log1p"):
        raise ValueError("nn.tabular_norm must be 'none' or 'log1p'")
    if not 0.0 <= float(params["collab_row_dropout"]) <= 1.0:
        raise ValueError("nn.collab_row_dropout must be in [0, 1]")
    if params["collab_row_dropout"] > 0.0 and (not params["use_tabular"] or params["tabular_norm"] != "log1p"):
        raise ValueError("nn.collab_row_dropout requires use_tabular=True and tabular_norm='log1p'")


def nn_config(cfg: Config) -> dict:
    raw = dict(cfg.nn)
    unknown = set(raw) - set(DEFAULTS)
    if unknown:
        raise ValueError(f"nn: unknown keys {sorted(unknown)}")
    arch = raw.get("arch", SHARED_DEFAULTS["arch"])
    if arch != "decoupled" and "disentangled_tabular" in raw:
        raise ValueError(f"nn.disentangled_tabular is not supported for arch={arch!r}")
    if arch not in ("solo_transformer", "decoupled"):
        for key in COLLAB_STREAM_DEFAULTS:
            if key in raw and (arch != "decoder" or raw[key]):
                raise ValueError(f"nn.{key} is not supported for arch={arch!r}")
    if arch == "mono_neuromorphic":
        for key in (*GRAPH_ONLY_DEFAULTS, *DECOUPLED_ONLY_DEFAULTS, *SOLO_ONLY_DEFAULTS):
            if key in raw:
                raise ValueError(f"nn.{key} is not supported for arch='mono_neuromorphic'")
        if raw.get("modality_dropout", 0.0) or raw.get("modality_dropout_end") is not None:
            raise ValueError("nn.modality_dropout is only supported for arch='decoder'")
        strip = set(GRAPH_ONLY_DEFAULTS) | set(DECOUPLED_ONLY_DEFAULTS) | set(SOLO_ONLY_DEFAULTS) | set(COLLAB_STREAM_DEFAULTS)
        params = {k: v for k, v in (DEFAULTS | MONO_DEFAULTS | raw).items() if k not in strip}
        if params["neg_per_feed"] or params["multitask"]:
            raise ValueError("mono_neuromorphic requires full feeds and a single scoring head")
        if params["numeric"] not in ("ple16", "raw"):
            raise ValueError("nn.numeric must be 'ple16' or 'raw'")
        if not 0 <= params["ema"] < 1:
            raise ValueError("nn.ema must be in [0, 1)")
    elif arch == "feed_graph":
        for key in (*DECOUPLED_ONLY_DEFAULTS, *SOLO_ONLY_DEFAULTS):
            if key in raw:
                raise ValueError(f"nn.{key} is not supported for arch='feed_graph'")
        strip = set(DECOUPLED_ONLY_DEFAULTS) | set(SOLO_ONLY_DEFAULTS) | set(COLLAB_STREAM_DEFAULTS)
        params = {k: v for k, v in (DEFAULTS | GRAPH_DEFAULTS | raw).items() if k not in strip}
        if params["neg_per_feed"] or params["multitask"]:
            raise ValueError("feed_graph requires full feeds and a single scoring head")
        if raw.get("modality_dropout", 0.0) or raw.get("modality_dropout_end") is not None:
            raise ValueError("nn.modality_dropout is only supported for arch='decoder'")
        normalize_pointwise_mode(params["pointwise"])
        for key in ("history_node_dropout", "graph_edge_dropout", "graph_cat_dropout"):
            if not 0.0 <= float(params[key]) <= 1.0:
                raise ValueError(f"nn.{key} must be in [0, 1]")
        if params["history_window"] is not None and int(params["history_window"]) < 1:
            raise ValueError("nn.history_window must be positive or None")
        _validate_collab_and_ema(params)
    elif arch == "decoupled":
        for key in ("typed_edge_bias", "modern_block", "fix_init"):
            if key in raw:
                raise ValueError(f"nn.{key} is only supported for arch='feed_graph'")
        for key in SOLO_ONLY_DEFAULTS:
            if key in raw:
                raise ValueError(f"nn.{key} is only supported for arch='solo_transformer'")
        strip = (set(GRAPH_ONLY_DEFAULTS) - {"collab_row_dropout", "use_numeric_ple"}) | set(SOLO_ONLY_DEFAULTS)
        params = {k: v for k, v in (DEFAULTS | DECOUPLED_DEFAULTS | raw).items() if k not in strip}
        if params["neg_per_feed"] or params["multitask"]:
            raise ValueError("decoupled requires full feeds and a single scoring head")
        if params["disentangled_tabular"]:
            if params["collab_row_dropout"] > 0.0:
                raise ValueError("nn.collab_row_dropout is incompatible with disentangled_tabular")
            if params["use_tabular"] and params["tabular_norm"] == "none":
                raise ValueError("nn.disentangled_tabular requires tabular_norm='log1p' when use_tabular=True")
        else:
            for key in COLLAB_STREAM_DEFAULTS:
                if key in raw:
                    raise ValueError(f"nn.{key} requires disentangled_tabular for arch='decoupled'")
                params.pop(key)
        if any(params[k] < 0 for k in ("enc_layers", "cross_layers", "set_layers")):
            raise ValueError("decoupled enc_layers, cross_layers and set_layers must be nonnegative")
        if any(params[k] < 1 for k in ("pair_metrics", "pair_proj_dim", "pair_gates")):
            raise ValueError("decoupled pair_metrics, pair_proj_dim and pair_gates must be positive")
        _validate_collab_and_ema(params)
    elif arch == "solo_transformer":
        for key in ("typed_edge_bias", "modern_block", "fix_init", "collab_row_dropout",
                    "history_sees_candidates", "history_attention", "numeric",
                    "history_node_dropout", "graph_edge_dropout", "graph_cat_dropout",
                    "history_window", "history_self_attention", "cat_to_history"):
            if key in raw:
                raise ValueError(f"nn.{key} is not supported for arch='solo_transformer'")
        strip = {"typed_edge_bias", "modern_block", "fix_init", "collab_row_dropout",
                 "history_sees_candidates", "history_attention", "numeric",
                 "history_node_dropout", "graph_edge_dropout", "graph_cat_dropout",
                 "history_window", "history_self_attention", "cat_to_history", "disentangled_tabular"}
        params = {k: v for k, v in (DEFAULTS | SOLO_DEFAULTS | raw).items() if k not in strip}
        if params["neg_per_feed"] or params["multitask"]:
            raise ValueError("solo_transformer requires full feeds and a single scoring head")
        if params["ema"] is not None and not 0 <= params["ema"] < 1:
            raise ValueError("nn.ema must be in [0, 1)")
        if any(params[k] < 0 for k in ("enc_layers", "cross_layers", "set_layers", "num_intents")):
            raise ValueError("solo_transformer enc_layers, cross_layers, set_layers and num_intents must be nonnegative")
        if any(params[k] < 1 for k in ("pair_metrics", "pair_proj_dim", "pair_gates")):
            raise ValueError("solo_transformer pair_metrics, pair_proj_dim and pair_gates must be positive")
        for key in ("empty_hist_prob", "hist_event_dropout"):
            if not 0.0 <= float(params[key]) <= 1.0:
                raise ValueError(f"nn.{key} must be in [0, 1]")
        hstu_min_denom = float(params["hstu_min_denom"])
        if not np.isfinite(hstu_min_denom) or hstu_min_denom < 1.0:
            raise ValueError("nn.hstu_min_denom must be finite and >= 1.0")
        if float(params["backbone_lr_mult"]) <= 0.0:
            raise ValueError("nn.backbone_lr_mult must be positive")
        if int(params["val_cv_folds"]) == 1:
            raise ValueError("nn.val_cv_folds must be 0 (off) or at least 2")
        if int(params["val_cv_folds"]) < 0:
            raise ValueError("nn.val_cv_folds must be nonnegative")
        if int(params["val_cv_epochs"]) < 1:
            raise ValueError("nn.val_cv_epochs must be positive")
        if int(params["val_cv_seed"]) < 0:
            raise ValueError("nn.val_cv_seed must be nonnegative")
    elif arch == "decoder":
        if raw.get("use_tabular"):
            raise ValueError("nn.use_tabular requires mono_neuromorphic, feed_graph or decoupled (or solo_transformer)")
        for key in (*GRAPH_ONLY_DEFAULTS, *DECOUPLED_ONLY_DEFAULTS, *SOLO_ONLY_DEFAULTS):
            if raw.get(key):
                raise ValueError(f"nn.{key} is not supported for arch='decoder'")
        strip = set(MONO_ONLY_DEFAULTS) | set(GRAPH_ONLY_DEFAULTS) | set(DECOUPLED_ONLY_DEFAULTS) | set(SOLO_ONLY_DEFAULTS) | set(COLLAB_STREAM_DEFAULTS)
        ignored = sorted(set(raw) & strip)
        if ignored:
            logger.warning(f"nn: arch='decoder' ignores arch-specific keys {ignored}")
        params = {**SHARED_DEFAULTS, **{k: v for k, v in raw.items() if k not in strip}}
    else:
        raise ValueError(f"nn: unknown architecture {arch!r}")

    if "aux_content_weight" in params:
        for key in ("cf_dropout", "it_dropout", "gd1_dropout"):
            if not 0.0 <= float(params[key]) <= 1.0:
                raise ValueError(f"nn.{key} must be in [0, 1]")
        if not float(params["aux_content_weight"]) >= 0.0:
            raise ValueError("nn.aux_content_weight must be nonnegative")
    if not 0.0 <= params["modality_dropout"] <= 1.0:
        raise ValueError("nn.modality_dropout must be in [0, 1]")
    if params["modality_dropout_end"] is not None and not 0.0 <= params["modality_dropout_end"] <= 1.0:
        raise ValueError("nn.modality_dropout_end must be in [0, 1]")
    if not 0.0 < params["modality_dropout_decay_frac"] <= 1.0:
        raise ValueError("nn.modality_dropout_decay_frac must be in (0, 1]")
    if params["prefetch_factor"] is not None and params["prefetch_factor"] < 1:
        raise ValueError("nn.prefetch_factor must be positive")
    if float(params["backbone_lr_mult"]) <= 0.0:
        raise ValueError("nn.backbone_lr_mult must be positive")
    if any(params[key] < 1 for key in ("max_steps", "eval_every", "batch_feeds", "eval_batch_feeds")):
        raise ValueError("nn max_steps, eval_every, batch_feeds and eval_batch_feeds must be positive")
    if params["buffer_feeds"] is not None and params["buffer_feeds"] < params["batch_feeds"]:
        raise ValueError("nn.buffer_feeds must be at least nn.batch_feeds")
    if any(params[key] < 0 for key in ("train_files", "workers", "save_every")):
        raise ValueError("nn train_files, workers and save_every must be nonnegative")
    return params


def modality_dropout_prob(step: int, max_steps: int, start: float, end: float | None, decay_frac: float) -> float:
    """Per-step modality dropout probability with optional linear decay over `decay_frac * max_steps`."""
    if end is None:
        return float(start)
    decay_steps = max(1, int(round(max_steps * decay_frac)))
    if decay_steps <= 1:
        return float(end) if step >= 1 else float(start)
    progress = min(1.0, max(0, step - 1) / (decay_steps - 1))
    return float(start + (end - start) * progress)


def to_device(batch: dict, device) -> dict:
    return {k: torch.as_tensor(v).to(device, non_blocking=True) for k, v in batch.items() if k != "rows"}


class TrainFeeds(IterableDataset):
    """Endless stream of train batches; shards are split between workers, reshuffled every pass."""

    def __init__(self, paths: list[Path], batch_feeds: int, neg_per_feed: int, seed: int, *,
                 train_cap_t1=None, data_cfg=None, tabular_columns=None, attention_budget=None,
                 full_batches_only=True, buffer_feeds: int | None = None,
                 include_train_pos: bool = False, train_user_filter=None):
        self.train_user_filter = train_user_filter
        self.paths, self.batch_feeds, self.neg_per_feed, self.seed = paths, batch_feeds, neg_per_feed, seed
        self.train_cap_t1, self.data_cfg, self.tabular_columns = train_cap_t1, data_cfg, tabular_columns
        self.attention_budget, self.full_batches_only = attention_budget, full_batches_only
        self.buffer_feeds = int(buffer_feeds or 4 * batch_feeds)
        self.include_train_pos = bool(include_train_pos)
        if self.buffer_feeds < batch_feeds:
            raise ValueError("buffer_feeds must be at least batch_feeds")

    def __iter__(self):
        info = get_worker_info()
        worker, workers = (info.id, info.num_workers) if info else (0, 1)
        rng = np.random.default_rng(self.seed + 1000 * worker)
        mine = self.paths[worker::workers]
        while True:
            emitted = False
            for path in rng.permutation(mine):
                block = read_feeds([Path(path)], "train", train_cap_t1=self.train_cap_t1,
                                   data_cfg=self.data_cfg, tabular_columns=self.tabular_columns,
                                   include_train_pos=self.include_train_pos,
                                   train_user_filter=self.train_user_filter)
                if not len(block):
                    continue
                positives = np.add.reduceat(block.target.astype(np.int64), block.c_off[:-1])
                feeds = rng.permutation(np.flatnonzero(positives > 0))
                stop = len(feeds) - self.batch_feeds + 1 if self.full_batches_only else len(feeds)
                for start in range(0, stop, self.batch_feeds if self.full_batches_only else self.buffer_feeds):
                    emitted = True
                    if self.full_batches_only:
                        yield collate(block, feeds[start:start + self.batch_feeds], self.neg_per_feed, rng)
                        continue
                    # Length-bucketed pooling: sort a 4x batch pool, then shuffle the resulting
                    # batches. Similar-length feeds share a padded batch, so less compute is wasted.
                    pool = group_by_lengths(block, feeds[start:start + self.buffer_feeds])
                    batches = list(feed_batches(block, pool, self.batch_feeds, self.attention_budget))
                    for index in rng.permutation(len(batches)):
                        yield [collate(block, batches[index])]
            if not emitted:
                raise ValueError(f"train worker {worker}: no usable batches in {len(mine)} shards")


class BlockTrainFeeds(IterableDataset):
    """Endless shuffled batches of one in-memory FeedBlock (NN CV on val folds).

    Kept worker-free on purpose: the block is already in RAM, and forking/spawning it into
    DataLoader workers would copy gigabytes per fold.
    """

    def __init__(self, block: FeedBlock, batch_feeds: int, seed: int):
        if batch_feeds < 1:
            raise ValueError("batch_feeds must be positive")
        self.block, self.batch_feeds, self.seed = block, batch_feeds, seed

    def __iter__(self):
        rng = np.random.default_rng(self.seed)
        while True:
            feeds = rng.permutation(len(self.block))
            if len(feeds) < self.batch_feeds:
                yield collate(self.block, feeds)
                continue
            for start in range(0, len(feeds) - self.batch_feeds + 1, self.batch_feeds):
                yield collate(self.block, feeds[start:start + self.batch_feeds])


def group_by_lengths(block: FeedBlock, feeds: np.ndarray) -> np.ndarray:
    """Group feeds into history length bands and then by candidate count."""
    candidates = block.c_off[feeds + 1] - block.c_off[feeds]
    history = block.h_off[feeds + 1] - block.h_off[feeds]
    return feeds[np.lexsort((candidates, history // 32))]


@torch.inference_mode()
def score_block(model, block: FeedBlock, batch_feeds: int, device, amp: bool,
                attention_budget=None) -> np.ndarray:
    """Scores of every candidate row of the block (in block row order)."""
    model.eval()
    scores = np.zeros(len(block.item_id), np.float32)
    order = (group_by_lengths(block, np.arange(len(block))) if attention_budget is not None
             else np.argsort(block.sizes, kind="stable"))
    for feeds in feed_batches(block, order, batch_feeds, attention_budget):
        batch = collate(block, feeds)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp):
            out = model(to_device(batch, device)).float().cpu().numpy()
        rows = batch["rows"]
        scores[rows[rows >= 0]] = out[rows >= 0]
    return scores


@torch.inference_mode()
def probability_block(model: NNRanker, block: FeedBlock, batch_feeds: int, device, amp: bool) -> np.ndarray:
    """P(y=1) for every candidate row of the block (in block row order)."""
    model.eval()
    probability = np.zeros(len(block.item_id), np.float32)
    order = np.argsort(block.sizes, kind="stable")
    for start in range(0, len(order), batch_feeds):
        batch = collate(block, order[start:start + batch_feeds])
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp):
            _, logits = model(to_device(batch, device), return_prob=True)
        rows = batch["rows"]
        probability[rows[rows >= 0]] = torch.sigmoid(logits.float()).cpu().numpy()[rows >= 0]
    return probability


def block_frame(block: FeedBlock) -> pl.DataFrame:
    sizes = block.sizes
    frame = pl.DataFrame({
        "feed_id": np.repeat(block.feed_id, sizes),
        "item_id": block.item_id,
        "hist_len": np.repeat(np.diff(block.h_off), sizes).astype(np.int32),
    })
    if block.target is not None:
        frame = frame.with_columns(pl.Series("target", block.target))
    return frame


def build_model(params: dict):
    arch = params.get("arch", "decoder")
    kwargs = {k: v for k, v in params.items() if k != "arch"}
    if arch == "mono_neuromorphic":
        return MonoTransformerRanker(**{k: kwargs[k] for k in (*MONO_KEYS, "tabular_features", "numeric_bins") if k in kwargs})
    if arch == "feed_graph":
        return FeedGraphRanker(**{k: kwargs[k] for k in GRAPH_KEYS if k in kwargs})
    if arch == "decoupled":
        decoupled_kwargs = {k: kwargs[k] for k in DECOUPLED_KEYS if k in kwargs}
        if decoupled_kwargs.get("disentangled_tabular"):
            decoupled_kwargs["tabular_columns"] = tuple(decoupled_kwargs.get("tabular_columns") or ())
            decoupled_kwargs.pop("tabular_features", None)
        else:
            for key in ("tabular_columns", *COLLAB_ENCODER_KEYS):
                decoupled_kwargs.pop(key, None)
        return DecoupledTransformerRanker(**decoupled_kwargs)
    if arch == "solo_transformer":
        solo_kwargs = {k: kwargs[k] for k in SOLO_KEYS if k in kwargs}
        solo_kwargs["tabular_columns"] = tuple(solo_kwargs.get("tabular_columns") or ())
        return SoloTransformerRanker(**solo_kwargs)
    if arch == "decoder":
        return NNRanker(**{k: kwargs[k] for k in MODEL_KEYS if k in kwargs})
    raise ValueError(f"Unknown checkpoint architecture: {arch!r}")


def fit_numeric_bins(files, data_cfg, train_cap_t1, seed, *,
                     value_fn=MonoTransformerRanker.numeric_values, unique_bins: bool = True,
                     train_user_filter=None):
    """Estimate boundaries from a reproducible sample of eligible train feeds."""
    rng = np.random.default_rng(seed)
    sampled = []
    shards = 0
    with torch.no_grad():
        for i in rng.permutation(len(files)):
            block = read_feeds([files[i]], "train", train_cap_t1=train_cap_t1, data_cfg=data_cfg,
                               train_user_filter=train_user_filter)
            if not len(block):
                continue
            feeds = rng.choice(len(block), min(128, len(block)), replace=False)
            for start in range(0, len(feeds), 16):
                batch = to_device(collate(block, feeds[start:start + 16]), "cpu")
                vals = value_fn(batch)
                sampled.append(vals[~batch["c_pad"]].numpy())
            shards += 1
            if shards == 8:
                break
    if not sampled:
        raise ValueError("No train feeds available to fit nn numeric boundaries")
    values = np.concatenate(sampled)
    fractions = np.linspace(0, 1, 17)
    out = []
    for col in values.T:
        finite = col[np.isfinite(col)]
        if not finite.size:
            out.append([])
            continue
        quantiles = np.quantile(finite, fractions)
        out.append((np.unique(quantiles) if unique_bins else quantiles).tolist())
    return out


def _checkpoint_numeric_bins(path: Path | None) -> list | None:
    """`numeric_bins` stored next to a checkpoint, if it is a full set (legacy files lack it)."""
    if path is None:
        return None
    meta_path = path.with_name("model.json")
    if not meta_path.exists():
        return None
    bins = json.loads(meta_path.read_text()).get("params", {}).get("numeric_bins")
    return bins if bins and len(bins) == N_NUMERIC_FEATURES else None


def _resolve_init_weights(value: str | Path | None) -> Path | None:
    if not value:
        return None
    candidate = Path(value)
    if candidate.is_dir():
        candidate = candidate / "model.pt"
    if candidate.exists():
        return candidate
    # Allow passing an experiment ID (resolved via $AVITO_WORK_DIR at runtime).
    exp_weights = run_dir(str(value)) / "model" / "model.pt"
    if exp_weights.exists():
        return exp_weights
    raise FileNotFoundError(f"init_weights checkpoint not found: {value!r}")


def _stream_seed(seed: int, start_step: int) -> int:
    """Shift the train stream seed on resume so shard and feed order do not replay from step 0."""
    return seed if start_step == 0 else seed + 1_000_003 * start_step


def _restore_ema_state(ema: AveragedModel, resume_state: dict) -> None:
    """Restore EMA weights and n_averaged from current, full-state, or legacy checkpoints."""
    ema_state = resume_state.get("ema")
    if ema_state is None:
        return
    has_module_prefix = any(key.startswith("module.") for key in ema_state)
    if has_module_prefix:
        ema.load_state_dict(ema_state)
    else:
        ema.module.load_state_dict(ema_state)
    n_avg = resume_state.get("ema_n_averaged")
    if n_avg is None and has_module_prefix:
        n_avg = ema_state.get("n_averaged")
    step = int(resume_state["step"])
    if n_avg is None or (int(n_avg) == 0 and step > 0):
        n_avg = max(1, step)
    ema.n_averaged.fill_(int(n_avg))


def _plain(value):
    """Convert numpy scalars/arrays recursively so checkpoints load with weights_only=True."""
    if isinstance(value, dict):
        return {k: _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    return value


def _step_number(path: Path) -> int:
    return int(path.stem.rsplit("_", 1)[-1])


def _latest_step_checkpoint(folder: Path) -> Path | None:
    files = sorted(folder.glob("step_*.pt"), key=_step_number)
    return files[-1] if files else None


def _resolve_resume_checkpoint(value: str | Path | None) -> Path | None:
    """Resolve resume_from: a .pt file, a checkpoints/ directory, a run dir, or an experiment ID."""
    if not value:
        return None
    candidate = Path(value)
    if candidate.is_file():
        return candidate
    if candidate.is_dir():
        nested = candidate / "checkpoints"
        if nested.is_dir():
            checkpoint = _latest_step_checkpoint(nested) or next(iter(sorted(nested.glob("best_step_*.pt"))), None)
            if checkpoint is not None:
                return checkpoint
        checkpoint = candidate / "checkpoint.pt"
        if checkpoint.exists():
            return checkpoint
        raise FileNotFoundError(f"no step_*.pt / checkpoint.pt found in {candidate}")
    folder = run_dir(str(value)) / "checkpoints"
    checkpoint = _latest_step_checkpoint(folder) if folder.is_dir() else None
    if checkpoint is None:
        legacy = run_dir(str(value)) / "checkpoint.pt"
        checkpoint = legacy if legacy.exists() else None
    if checkpoint is not None:
        return checkpoint
    raise FileNotFoundError(
        f"resume checkpoint not found for {value!r}: expected checkpoints/step_*.pt in its run directory"
    )


_NO_DECAY_NAMES = (
    "bias_cos", "bias_cat", "bias_recency", "bias_event", "bias_source",
    "bias_type", "set_center_scale", "log_tau", "thresholds", "slots",
)
_COLLAB_PREFIXES = ("tabular.", "collab_set.", "collab_norm.", "collab_head.", "coverage_gate.")


def optimizer_for(model, params, no_decay_mode: bool):
    if not no_decay_mode:
        return torch.optim.AdamW(model.parameters(), lr=params["lr"], weight_decay=params["weight_decay"])
    embeddings = {id(module.weight) for module in model.modules() if isinstance(module, torch.nn.Embedding)}
    backbone_lr_mult = float(params.get("backbone_lr_mult", 1.0))
    lr = float(params["lr"])
    wd = float(params["weight_decay"])
    betas = tuple(params["betas"])
    if backbone_lr_mult == 1.0:
        decay, no_decay = [], []
        for name, param in model.named_parameters():
            if not param.requires_grad:
                continue
            is_no_decay = param.ndim < 2 or name.endswith(_NO_DECAY_NAMES) or id(param) in embeddings
            (no_decay if is_no_decay else decay).append(param)
        return torch.optim.AdamW(
            [{"params": decay}, {"params": no_decay, "weight_decay": 0}],
            lr=lr, weight_decay=wd, betas=betas,
        )

    collab_decay, collab_no_decay = [], []
    backbone_decay, backbone_no_decay = [], []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        is_no_decay = param.ndim < 2 or name.endswith(_NO_DECAY_NAMES) or id(param) in embeddings
        if name.startswith(_COLLAB_PREFIXES):
            (collab_no_decay if is_no_decay else collab_decay).append(param)
        else:
            (backbone_no_decay if is_no_decay else backbone_decay).append(param)
    groups = [
        {"params": collab_decay, "lr": lr, "weight_decay": wd},
        {"params": collab_no_decay, "lr": lr, "weight_decay": 0.0},
        {"params": backbone_decay, "lr": lr * backbone_lr_mult, "weight_decay": wd},
        {"params": backbone_no_decay, "lr": lr * backbone_lr_mult, "weight_decay": 0.0},
    ]
    return torch.optim.AdamW([g for g in groups if g["params"]], lr=lr, weight_decay=wd, betas=betas)


def train_nn(cfg: Config) -> dict:
    auxiliary = cfg.get("auxiliary")
    task = auxiliary.get("task") if auxiliary is not None else None
    if task == "history_revisit":
        from .history_revisit import train_history_revisit
        return train_history_revisit(cfg)
    if auxiliary is not None and task not in ("masked_f123", "same_item_pairwise"):
        raise ValueError(f"Unsupported nn auxiliary task {task!r}")

    params = nn_config(cfg)
    if task is not None and (params["arch"] != "solo_transformer" or params["val_cv_folds"]
                             or params["neg_per_feed"] or params.get("use_pos_tower")):
        raise ValueError("Solo auxiliary tasks require full train feeds without val CV or a position tower")

    restoration = None
    if task == "masked_f123":
        from .masked_f123 import MaskedF123, attach_head, masked_mse, restore_metrics
        restoration = MaskedF123.from_config(auxiliary)
    train_user_filter = restoration.training_users if restoration is not None else None
    if int(params.get("val_cv_folds", 0)):
        return train_nn_cv(cfg, params)
    arch = params["arch"]
    mono = arch == "mono_neuromorphic"
    graph = arch == "feed_graph"
    decoupled = arch == "decoupled"
    solo = arch == "solo_transformer"
    full = mono or graph or decoupled or solo
    use_aux = solo or (decoupled and params["disentangled_tabular"])
    train_cap_t1 = params["train_cap_t1"]
    tabular = bool(params.get("use_tabular")) if full else False
    tabular_columns = ((params["tabular_columns"] or MONO_TABULAR_COLUMNS) if tabular else None)
    data_cfg = cfg.data.to_dict() if full else None
    if tabular_columns:
        validate_tabular_config(data_cfg, tabular_columns)
    checkpoint_cfg = cfg.get("checkpoint", {}) or {}
    params["save_every"] = int(checkpoint_cfg.get("save_every", params["save_every"]))
    keep_last = int(checkpoint_cfg.get("keep_last", 2))
    save_best = bool(checkpoint_cfg.get("save_best", True))
    if keep_last < 1:
        raise ValueError("checkpoint.keep_last must be at least 1")
    resume_from = checkpoint_cfg.get("resume_from", params.get("resume_from"))
    init_weights_path = _resolve_init_weights(params.get("init_weights"))
    resume_path = _resolve_resume_checkpoint(resume_from)
    if init_weights_path is not None and resume_path is not None:
        raise ValueError("nn.init_weights and resume_from are mutually exclusive")
    resume_state = (
        torch.load(resume_path, map_location="cpu", weights_only=True) if resume_path is not None else None
    )
    auxiliary_snapshot = _plain(auxiliary)
    if resume_state is not None and resume_state.get("auxiliary") != auxiliary_snapshot:
        raise ValueError("The checkpoint and current config use different auxiliary tasks or settings")
    start_step = int(resume_state["step"]) if resume_state is not None else 0
    files = impression_files("train")
    if params["train_files"]:
        files = files[: params["train_files"]]
    if not files:
        raise ValueError("No train shards available")
    out, sink, seed = prepare_run(cfg)
    torch.manual_seed(seed)
    stream_seed = _stream_seed(seed, start_step)
    device = torch.device(params["device"] if torch.cuda.is_available() or params["device"] == "cpu" else "cpu")
    amp = bool(params["amp"]) and device.type == "cuda"
    eval_amp = amp and not full

    started = time.time()
    val_paths = impression_files("val")
    val_blocks = [read_feeds(paths, "val", data_cfg=data_cfg, tabular_columns=tabular_columns)
                  for paths in ([[path] for path in val_paths] if mono else [val_paths])]
    val_frame = pl.concat([block_frame(block) for block in val_blocks])
    logger.info(f"val: {sum(map(len, val_blocks))} feeds, {len(val_frame)} candidates, "
                f"{time.time() - started:.0f}s")
    runner = Runner(cfg, out, None, val_frame["target"].to_numpy(), val_frame["feed_id"].to_numpy(),
                    [HOOKS.build(h) for h in cfg.hooks], keep_last=mono or restoration is not None)

    budget = params["attention_budget"] if full else None
    stream = TrainFeeds(files, params["batch_feeds"], params["neg_per_feed"], stream_seed, train_cap_t1=train_cap_t1,
                        data_cfg=data_cfg, tabular_columns=tabular_columns, attention_budget=budget,
                        full_batches_only=not full, buffer_feeds=params["buffer_feeds"],
                        include_train_pos=bool(params.get("use_pos_tower")),
                        train_user_filter=train_user_filter)
    workers = min(params["workers"], len(files))
    if task == "same_item_pairwise":
        from .same_item import SameItemTrainFeeds, same_item_pairwise_loss
        stream = SameItemTrainFeeds(
            files, params["batch_feeds"], stream_seed, auxiliary=auxiliary,
            train_cap_t1=train_cap_t1, data_cfg=data_cfg, tabular_columns=tabular_columns,
            attention_budget=budget,
        )
        workers = 0
    loader = DataLoader(stream, batch_size=None, num_workers=workers, pin_memory=device.type == "cuda",
                        prefetch_factor=params["prefetch_factor"] if workers else None, persistent_workers=bool(workers),
                        # fork after polars started its thread pool deadlocks the workers
                        multiprocessing_context="spawn" if workers else None)

    if mono:
        model_params = {k: params[k] for k in MONO_KEYS}
        model_params.update(arch=arch, tabular_features=len(tabular_columns or []))
        if params["numeric"] == "ple16":
            model_params["numeric_bins"] = fit_numeric_bins(files, data_cfg, train_cap_t1, seed)
    elif graph or decoupled or solo:
        keys = GRAPH_KEYS if graph else (DECOUPLED_KEYS if decoupled else SOLO_KEYS)
        model_params = {k: params[k] for k in keys if k in params}
        if use_aux:
            model_params.update(
                arch=arch,
                tabular_columns=list(tabular_columns) if tabular_columns else None,
            )
        else:
            model_params.pop("tabular_columns", None)
            model_params.update(arch=arch, tabular_features=len(tabular_columns or []))
        if params.get("use_numeric_ple"):
            pre_bins = _checkpoint_numeric_bins(init_weights_path)
            if resume_state is not None:
                candidate_bins = resume_state.get("model_params", {}).get("numeric_bins")
                if candidate_bins and len(candidate_bins) == N_NUMERIC_FEATURES:
                    pre_bins = candidate_bins
            model_params["numeric_bins"] = pre_bins or fit_numeric_bins(
                files, data_cfg, train_cap_t1, seed, value_fn=feed_numeric_values, unique_bins=False,
                train_user_filter=train_user_filter,
            )
    else:
        model_params = {k: params[k] for k in MODEL_KEYS}

    model = build_model(model_params).to(device)
    if init_weights_path is not None:
        state = torch.load(init_weights_path, map_location="cpu", weights_only=True)
        missing, unexpected = model.load_state_dict(state, strict=False)
        logger.info(f"init_weights {init_weights_path}: missing={missing}, unexpected={unexpected}")
        if getattr(model, "numeric", None) is not None and "numeric.edges" in state:
            model_params["numeric_bins"] = model.numeric.edges.detach().cpu().tolist()

    if restoration is not None:
        attach_head(model)
    use_ema = bool(params.get("ema")) and full
    ema = AveragedModel(model, multi_avg_fn=get_ema_multi_avg_fn(params["ema"])) if use_ema else None
    loss_fn = LOSSES.build({"type": params["loss"]})
    optimizer = optimizer_for(model, params, full)
    base_lrs = [group["lr"] for group in optimizer.param_groups]

    feeds_seen, rows_seen, best_state, best_ema_n_averaged = 0, 0, None, None
    if resume_state is not None:
        model.load_state_dict(resume_state["model"])
        if ema is not None:
            _restore_ema_state(ema, resume_state)
        optimizer.load_state_dict(resume_state["optimizer"])
        # Re-apply the current config's base LR: the new schedule may have a different
        # total budget (e.g. extend 100k -> 200k), so the checkpoint's last LR is not a base.
        for group, base_lr in zip(optimizer.param_groups, base_lrs):
            group["lr"] = base_lr
            group["initial_lr"] = base_lr
        feeds_seen = int(resume_state.get("feeds_seen", 0))
        rows_seen = int(resume_state.get("rows_seen", 0))
        if resume_state.get("best"):
            runner.best = resume_state["best"]
        runner.evals_since_best = int(resume_state.get("evals_since_best", 0))
        best_state = resume_state.get("best_state")
        if ema is not None and best_state is not None:
            best_ema_n_averaged = (
                int(resume_state["ema_n_averaged"])
                if resume_state.get("ema_n_averaged") is not None and int(runner.best["step"]) == start_step
                else max(1, int(runner.best["step"]))
            )
        best_pred = resume_state.get("best_pred")
        if best_pred is not None:
            runner.best_pred = best_pred.cpu().numpy() if torch.is_tensor(best_pred) else np.asarray(best_pred)
        logger.info(
            f"resume_from {resume_path}: step {start_step}, feeds {feeds_seen}, rows {rows_seen}, "
            f"stream_seed {stream_seed}"
        )

    total = params["max_steps"]
    if start_step >= total:
        raise ValueError(f"nn.resume_from step {start_step} >= nn.max_steps {total}")
    warmup = max(1, params["warmup"])

    def lr_lambda(step):  # linear warmup, cosine decay to 5%
        if step < warmup:
            return (step + 1) / warmup
        progress = min(1.0, (step - warmup) / max(1, total - warmup))
        return 0.05 + 0.95 * 0.5 * (1 + np.cos(np.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lr_lambda, last_epoch=start_step if start_step > 0 else -1
    )
    n_params = sum(p.numel() for p in model.parameters())
    logger.info(f"nn: {n_params / 1e6:.2f}M parameters, device {device}, {len(files)} train shards, {params}")
    for hook in runner.hooks:
        hook.before_run(runner)

    running = []

    def save(folder: Path):
        folder.mkdir(parents=True, exist_ok=True)
        weights = {k: v for k, v in best_state.items() if not k.startswith("f123_head.")}
        torch.save(weights, folder / "model.pt")
        meta = {"type": "nn_ranker", "params": model_params, "best_step": runner.best["step"]}
        if full:
            meta.update(data=data_cfg, tabular_columns=tabular_columns, attention_budget=budget,
                        eval_batch_feeds=params["eval_batch_feeds"])
        (folder / "model.json").write_text(json.dumps(meta, indent=1))

    checkpoints_dir = out / "checkpoints"

    def save_checkpoint(step: int, kind: str = "step"):
        """Full resumable state in checkpoints/{best_,}step_<NNNNNNNNN>.pt."""
        model_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
        ema_state = (
            {k: v.detach().cpu() for k, v in ema.module.state_dict().items()}
            if ema is not None else None
        )
        ema_n_averaged = int(ema.n_averaged.item()) if ema is not None else None
        if kind == "best":
            if best_state is None:
                return
            model_state = best_state
            ema_state = best_state
            if ema is not None:
                ema_n_averaged = best_ema_n_averaged if best_ema_n_averaged is not None else max(1, int(step))
        state = {
            "model": model_state,
            "ema": ema_state,
            "ema_n_averaged": ema_n_averaged,
            "optimizer": _plain(optimizer.state_dict()),
            "step": step,
            "feeds_seen": feeds_seen,
            "rows_seen": rows_seen,
            "best": _plain(runner.best),
            "evals_since_best": runner.evals_since_best,
            "best_state": best_state,
            "best_pred": torch.as_tensor(runner.best_pred) if runner.best_pred is not None else None,
            "model_params": _plain(model_params),
            "auxiliary": auxiliary_snapshot,
        }
        checkpoints_dir.mkdir(parents=True, exist_ok=True)
        name = f"{'best_' if kind == 'best' else ''}step_{step:09d}.pt"
        tmp = checkpoints_dir / f"{name}.tmp"
        torch.save(state, tmp)
        os.replace(tmp, checkpoints_dir / name)
        if kind == "step":
            files = sorted(checkpoints_dir.glob("step_*.pt"), key=_step_number)
            for old in files[:-keep_last]:
                old.unlink()
        else:
            for old in checkpoints_dir.glob("best_step_*.pt"):
                if old.name != name:
                    old.unlink()

    fit_started = time.time()
    model.train()
    for step, loaded in enumerate(loader, start=start_step + 1):
        microbatches = loaded if full else [loaded]
        feed_counts = [len(batch["c_pad"]) for batch in microbatches]
        row_counts = [int((~batch["c_pad"]).sum()) for batch in microbatches]
        # Match the unsplit objective for both feed- and row-averaged losses.
        counts = row_counts if params["loss"] == "bce" else feed_counts
        total_count = sum(counts)
        optimizer.zero_grad(set_to_none=True)
        step_loss = torch.zeros((), device=device)
        drop_prob = (
            modality_dropout_prob(step, total, params["modality_dropout"],
                                  params["modality_dropout_end"], params["modality_dropout_decay_frac"])
            if (not full or solo or decoupled) else 0.0
        )
        if restoration is not None:
            mask_rng = torch.Generator(device=device).manual_seed(seed + step)
        for batch, count in zip(microbatches, counts):
            batch = to_device(batch, device)
            if restoration is not None:
                batch, recovery_target, recovery_valid = restoration.prepare(batch, generator=mask_rng)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp):
                if restoration is not None:
                    scores, s_content, candidate_features = model(
                        batch, return_aux=True, return_candidate_features=True, modality_dropout=drop_prob,
                    )
                    recovered = model.f123_head(candidate_features)
                elif use_aux:
                    scores, s_content = model(batch, return_aux=True, modality_dropout=drop_prob)
                elif decoupled:
                    scores = model(batch, modality_dropout=drop_prob)
                elif full:
                    scores = model(batch)
                elif params["multitask"]:
                    scores, probability_logits = model(batch, return_prob=True, modality_dropout=drop_prob)
                else:
                    scores = model(batch, modality_dropout=drop_prob)
            keep = ~batch["c_pad"]
            loss = loss_fn(scores.float(), batch["target"], batch["c_pad"])
            if use_aux and model.tabular is not None and params["aux_content_weight"] > 0.0:
                loss = loss + float(params["aux_content_weight"]) * loss_fn(
                    s_content.float(), batch["target"], batch["c_pad"]
                )
            elif params["multitask"]:
                bce = F.binary_cross_entropy_with_logits(
                    probability_logits[keep].float(), batch["target"][keep].float()
                )
                loss = loss + params["prob_weight"] * bce
            if restoration is not None and restoration.loss_weight:
                loss = loss + restoration.loss_weight * masked_mse(recovered, recovery_target, recovery_valid)
            if task == "same_item_pairwise":
                loss = loss + float(auxiliary.loss_weight) * same_item_pairwise_loss(
                    scores, batch, std_floor=float(auxiliary.score_std_floor),
                )
            loss = loss * (count / total_count)
            loss.backward()
            step_loss += loss.detach()
        torch.nn.utils.clip_grad_norm_(model.parameters(), params["grad_clip"])
        optimizer.step()
        if ema is not None:
            ema.update_parameters(model)
        scheduler.step()
        feeds_seen += sum(feed_counts)
        rows_seen += sum(row_counts)
        running.append(step_loss.item())

        if step % params["eval_every"] == 0 or step == total:
            logger.info(f"step {step}: train loss {np.mean(running):.4f}, lr {scheduler.get_last_lr()[0]:.2e}, "
                        f"{feeds_seen} feeds, {time.time() - fit_started:.0f}s")
            running = []
            previous = runner.best["step"]
            evaluated = ema.module if ema is not None else model
            runner.evaluate(step, lambda _: np.concatenate([
                score_block(evaluated, block, params["eval_batch_feeds"], device, eval_amp, budget)
                for block in val_blocks
            ]))
            if runner.best["step"] != previous:
                best_state = copy.deepcopy({k: v.detach().cpu() for k, v in evaluated.state_dict().items()})
                if ema is not None:
                    best_ema_n_averaged = int(ema.n_averaged.item())
            if save_best:
                save_checkpoint(runner.best["step"], kind="best")
            model.train()
            if runner.should_stop:
                break
        if params["save_every"] and step % params["save_every"] == 0:
            if best_state is not None:
                save(out / "model")
            save_checkpoint(step)
            logger.info(f"step {step}: checkpoint saved to {out / 'checkpoints'}")
        if step >= total:
            break

    save_checkpoint(step)
    if save_best and best_state is not None:
        save_checkpoint(runner.best["step"], kind="best")

    if params["multitask"]:
        if best_state is not None:
            model.load_state_dict(best_state)
        probability = probability_block(model, val_blocks[0], params["eval_batch_feeds"], device, eval_amp)
        val_frame.select("feed_id", "item_id").with_columns(
            pl.Series("probability", probability)
        ).write_parquet(out / "prob_pred.parquet")

    # feeds/rows: what the model has seen (with repeats over passes); n_features: raw input fields
    train_info = {"feeds": feeds_seen, "rows": rows_seen, "shards": len(files), "parameters": n_params}
    fit_seconds = time.time() - fit_started
    if restoration is not None:
        model.load_state_dict(best_state)
        totals = np.zeros(2, dtype=np.float64)
        valid_count = 0
        for path in files:
            holdout = read_feeds([path], "train", train_cap_t1=train_cap_t1, data_cfg=data_cfg,
                                 train_user_filter=restoration.holdout_users)
            if not len(holdout):
                continue
            metrics = restore_metrics(model, holdout, device, params["eval_batch_feeds"], budget, seed)
            count = metrics["valid_count"]
            if count:
                totals += count * np.array([metrics["mse"], metrics["shuffled_mse"]])
                valid_count += count
        if valid_count:
            mse, shuffled_mse = (totals / valid_count).tolist()
            train_info["restoration"] = dict(valid_count=valid_count, mse=mse, shuffled_mse=shuffled_mse)
        else:
            logger.warning("No eligible held-out user pairs for f1–f3 restoration diagnostics")
    finish(cfg, out, runner, val_frame, train_info, N_INPUTS + len(tabular_columns or []),
           fit_seconds, save, None)
    logger.remove(sink)
    return runner.results


def _feed_zscore(scores: np.ndarray, block: FeedBlock) -> np.ndarray:
    """Per-feed z-score of scores laid out in block row order (feeds are contiguous)."""
    sizes = np.diff(block.c_off).astype(np.int64)
    counts = np.maximum(sizes, 1)
    values = np.asarray(scores, np.float64)
    centered = values - np.repeat(np.add.reduceat(values, block.c_off[:-1]) / counts, sizes)
    std = np.sqrt(np.repeat(np.add.reduceat(centered ** 2, block.c_off[:-1]) / counts, sizes))
    return (centered / np.maximum(std, 1e-9)).astype(np.float32)


def train_nn_cv(cfg: Config, params: dict) -> dict:
    """5-fold OOF finetune of a trained Solo on val (`nn.val_cv_folds`).

    Fold k trains on the other folds of val and is evaluated on fold k every ~0.25 epoch;
    the best held-fold state is kept for OOF val, honest aged-val and test (mean of the
    per-feed z-scores of the fold models). Val rows come from the same `user_folds` split
    as Stage2, so users never cross folds.
    """
    from .cv import user_folds

    if params["arch"] != "solo_transformer":
        raise ValueError("nn.val_cv_folds is implemented for arch='solo_transformer' only")
    if params.get("resume_from"):
        raise ValueError("nn.resume_from is not supported with nn.val_cv_folds")
    folds = int(params["val_cv_folds"])
    train_cap_t1 = params["train_cap_t1"]
    tabular = bool(params.get("use_tabular"))
    tabular_columns = (params["tabular_columns"] or MONO_TABULAR_COLUMNS) if tabular else None
    data_cfg = cfg.data.to_dict()
    if tabular_columns:
        validate_tabular_config(data_cfg, tabular_columns)
    init_weights_path = _resolve_init_weights(params.get("init_weights"))

    out, sink, seed = prepare_run(cfg)
    device = torch.device(params["device"] if torch.cuda.is_available() or params["device"] == "cpu" else "cpu")
    amp = bool(params["amp"]) and device.type == "cuda"
    started = time.time()

    val_paths = impression_files("val")
    val_block = read_feeds(val_paths, "val", data_cfg=data_cfg, tabular_columns=tabular_columns)
    if val_block.target is None or not len(val_block):
        raise ValueError("nn.val_cv_folds needs a non-empty labelled val split")
    val_frame = block_frame(val_block)
    if init_weights_path is None:
        raise ValueError("nn.val_cv_folds needs nn.init_weights (start each fold from the trained ranker)")

    meta = pl.concat([pl.read_parquet(p, columns=["feed_id", "user_id"]) for p in val_paths])
    fold_seed = int(params["val_cv_seed"])
    fold_by_feed = dict(zip(meta["feed_id"].to_list(), user_folds(
        meta["user_id"].to_numpy(), folds, fold_seed).tolist()))
    fold = np.array([fold_by_feed[int(feed)] for feed in val_block.feed_id], np.int64)
    logger.info(f"nn cv: {folds} folds by user, val {val_block.feed_id.shape[0]} feeds, "
                f"{len(val_block.item_id)} candidates, init {init_weights_path}")

    model_params = {k: params[k] for k in SOLO_KEYS if k in params}
    model_params["arch"] = params["arch"]
    model_params["tabular_columns"] = list(tabular_columns) if tabular_columns else None
    if params.get("use_numeric_ple"):
        bins = _checkpoint_numeric_bins(init_weights_path)
        if bins is None:
            bins = fit_numeric_bins(impression_files("train"), data_cfg, train_cap_t1, seed,
                                    value_fn=feed_numeric_values, unique_bins=False)
        model_params["numeric_bins"] = bins
    init_state = torch.load(init_weights_path, map_location="cpu", weights_only=True)
    model_for_params = build_model(model_params)
    n_params = sum(p.numel() for p in model_for_params.parameters())
    del model_for_params

    runner = Runner(cfg, out, None, val_frame["target"].to_numpy(), val_frame["feed_id"].to_numpy(),
                    [HOOKS.build(h) for h in cfg.hooks], keep_last=False)
    for hook in runner.hooks:
        hook.before_run(runner)

    batch_feeds = int(params["batch_feeds"])
    epochs = int(params["val_cv_epochs"])
    oof = np.full(len(val_block.item_id), np.nan, np.float64)
    fold_states, fold_ndcg, fold_steps, feeds_seen, rows_seen = [], [], [], 0, 0

    def train_fold(k: int, train_block: FeedBlock, held_block: FeedBlock) -> tuple[dict, float, int, np.ndarray]:
        steps_per_epoch = max(1, len(train_block) // batch_feeds)
        total = steps_per_epoch * epochs
        eval_every = max(1, steps_per_epoch // 4)
        held_feed = np.repeat(held_block.feed_id, np.diff(held_block.c_off))
        held_y = held_block.target

        torch.manual_seed(seed + k)
        model = build_model(model_params).to(device)
        missing, unexpected = model.load_state_dict(init_state, strict=False)
        logger.info(f"fold {k}: init_weights missing={len(missing)}, unexpected={unexpected}")
        ema = (AveragedModel(model, multi_avg_fn=get_ema_multi_avg_fn(params["ema"]))
               if params.get("ema") else None)
        loss_fn = LOSSES.build({"type": params["loss"]})
        optimizer = optimizer_for(model, params, True)
        warmup = max(1, int(params["warmup"]))
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: (
            (step + 1) / warmup if step < warmup else
            0.05 + 0.95 * 0.5 * (1 + np.cos(np.pi * min(1.0, (step - warmup) / max(1, total - warmup))))
        ), last_epoch=-1)
        loader = DataLoader(BlockTrainFeeds(train_block, batch_feeds, seed + 1000 * k), batch_size=None, num_workers=0)

        def evaluate() -> tuple[float, dict]:
            evaluated = ema.module if ema is not None else model
            scores = score_block(evaluated, held_block, params["eval_batch_feeds"], device, False,
                                 params["attention_budget"])
            state = {key: value.detach().cpu() for key, value in evaluated.state_dict().items()}
            return float(ndcg(held_feed, scores, held_y)), state

        best_ndcg, best_state = evaluate()
        best_step = 0
        folder = out / "model"
        folder.mkdir(parents=True, exist_ok=True)
        torch.save(best_state, folder / f"fold_{k}.pt")
        logger.info(f"fold {k}: step 0 held ndcg {best_ndcg:.5f}")
        running = []
        model.train()
        for step, batch in enumerate(loader, start=1):
            batch = to_device(batch, device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp):
                scores, s_content = model(batch, return_aux=True)
            loss = loss_fn(scores.float(), batch["target"], batch["c_pad"])
            if model.tabular is not None and float(params["aux_content_weight"]) > 0.0:
                loss = loss + float(params["aux_content_weight"]) * loss_fn(
                    s_content.float(), batch["target"], batch["c_pad"])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), params["grad_clip"])
            optimizer.step()
            if ema is not None:
                ema.update_parameters(model)
            scheduler.step()
            running.append(loss.item())
            if step % eval_every == 0 or step == total:
                value, state = evaluate()
                logger.info(f"fold {k}: step {step}/{total} loss {np.mean(running):.4f} held ndcg {value:.5f}")
                running = []
                if value > best_ndcg:
                    best_ndcg, best_state, best_step = value, state, step
                    torch.save(best_state, folder / f"fold_{k}.pt")
                model.train()
                if step >= total:
                    break

        model.load_state_dict(best_state)
        held_scores = score_block(model, held_block, params["eval_batch_feeds"], device, False,
                                  params["attention_budget"])
        logger.info(f"fold {k}: best held ndcg {best_ndcg:.5f} @ {best_step}")
        return best_state, best_ndcg, best_step, held_scores

    for k in range(folds):
        train_idx = np.flatnonzero(fold != k)
        held_idx = np.flatnonzero(fold == k)
        if not len(held_idx):
            raise ValueError(f"nn cv fold {k} is empty; reduce nn.val_cv_folds")
        train_block = select_feeds(val_block, train_idx)
        held_block = select_feeds(val_block, held_idx)
        positives = np.add.reduceat(train_block.target.astype(np.int64), train_block.c_off[:-1])
        if len(train_block) and int(positives.min()) == 0:
            train_block = select_feeds(train_block, np.flatnonzero(positives > 0))
        held_rows = np.concatenate([np.arange(val_block.c_off[i], val_block.c_off[i + 1]) for i in held_idx])
        feeds_seen += len(train_block)
        rows_seen += len(train_block.item_id)
        state, value, best_step, held_scores = train_fold(k, train_block, held_block)
        oof[held_rows] = held_scores
        fold_states.append(state)
        fold_ndcg.append(value)
        fold_steps.append(best_step)
        del train_block, held_block

    if not np.isfinite(oof).all():
        raise RuntimeError("nn cv: OOF predictions are incomplete")
    runner.evaluate(int(sum(fold_steps)), lambda _: oof)

    def save(folder: Path):
        folder.mkdir(parents=True, exist_ok=True)
        for k, state in enumerate(fold_states):
            torch.save(state, folder / f"fold_{k}.pt")
        meta_out = {
            "type": "nn_cv", "params": model_params, "folds": folds, "fold_seed": fold_seed,
            "fold_ndcg": [round(float(v), 6) for v in fold_ndcg], "fold_steps": fold_steps,
            "data": data_cfg, "tabular_columns": tabular_columns,
            "attention_budget": params["attention_budget"],
            "eval_batch_feeds": params["eval_batch_feeds"],
        }
        (folder / "model.json").write_text(json.dumps(meta_out, indent=1))

    train_info = {"feeds": feeds_seen, "rows": rows_seen, "shards": len(val_paths), "parameters": n_params,
                  "folds": folds, "fold_ndcg": [round(float(v), 6) for v in fold_ndcg], "fold_steps": fold_steps}
    finish(cfg, out, runner, val_frame, train_info, N_INPUTS + len(tabular_columns or []),
           time.time() - started, save, None)
    logger.remove(sink)
    return runner.results


def _predict_nn_cv(model_dir: Path, meta: dict, split: str, device: str, batch_feeds: int | None,
                   data_cfg: dict | None, max_shards: int | None, oof: bool) -> pl.DataFrame:
    """Score `split` with the fold models of a `nn_cv` run."""
    from .cv import user_folds

    params = meta["params"]
    folds = int(meta["folds"])
    if oof and split != "val":
        raise ValueError("--oof is only defined for split='val'")
    dev = torch.device(device if torch.cuda.is_available() else "cpu")
    amp = dev.type == "cuda" and params.get("arch") == "decoder"
    if batch_feeds is None:
        batch_feeds = meta.get("eval_batch_feeds", 128)
    attention_budget = meta.get("attention_budget")

    models = []
    for k in range(folds):
        model = build_model(params)
        model.load_state_dict(torch.load(model_dir / f"fold_{k}.pt", map_location="cpu", weights_only=True))
        models.append(model.to(dev))

    fold_of_feed = None
    if oof:
        val_meta = pl.concat([pl.read_parquet(p, columns=["feed_id", "user_id"]) for p in impression_files("val")])
        assignment = user_folds(val_meta["user_id"].to_numpy(), folds, int(meta["fold_seed"]))
        fold_of_feed = dict(zip(val_meta["feed_id"].to_list(), assignment.tolist()))

    effective_data = {**(meta.get("data") or {}), **(data_cfg or {})}
    files = impression_files(split)
    if max_shards is not None:
        if max_shards < 1:
            raise ValueError("max_shards must be positive")
        files = files[:max_shards]
    parts = []
    for path in files:
        block = read_feeds([path], split, data_cfg=effective_data, tabular_columns=meta.get("tabular_columns"))
        keys = block_frame(block).select("feed_id", "item_id")
        if oof:
            block_folds = np.array([fold_of_feed.get(int(feed), -1) for feed in block.feed_id], np.int64)
            if (block_folds < 0).any():
                raise ValueError(f"{path}: feeds missing from the val fold assignment")
            scores = np.zeros(len(block.item_id), np.float32)
            for k in range(folds):
                index = np.flatnonzero(block_folds == k)
                if not len(index):
                    continue
                sub = select_feeds(block, index)
                rows = np.concatenate([np.arange(block.c_off[i], block.c_off[i + 1]) for i in index])
                scores[rows] = score_block(models[k], sub, batch_feeds, dev, amp, attention_budget)
        else:
            total = np.zeros(len(block.item_id), np.float64)
            for model in models:
                total += _feed_zscore(score_block(model, block, batch_feeds, dev, amp, attention_budget), block)
            scores = (total / folds).astype(np.float32)
        parts.append(keys.with_columns(pl.Series("score", scores)))
    return pl.concat(parts)


def predict_nn(
    model_dir: Path,
    split: str,
    device: str = "cuda",
    batch_feeds: int | None = None,
    data_cfg: dict | None = None,
    max_shards: int | None = None,
    oof: bool = False,
) -> pl.DataFrame:
    """feed_id, item_id, score for every candidate of the split (shard by shard).

    `type=nn_cv` runs (5-fold finetune on val, `nn.val_cv_folds`) average the per-feed
    z-scored scores of the fold models; with `oof=True` on val each feed is scored by the
    fold model that did not train on it (honest aged-val)."""
    meta = json.loads((model_dir / "model.json").read_text())
    if meta.get("type") == "nn_cv":
        return _predict_nn_cv(model_dir, meta, split, device, batch_feeds, data_cfg, max_shards, oof)
    model = build_model(meta["params"])
    model.load_state_dict(torch.load(model_dir / "model.pt", map_location="cpu", weights_only=True))
    dev = torch.device(device if torch.cuda.is_available() else "cpu")
    amp = dev.type == "cuda" and meta["params"].get("arch", "decoder") == "decoder"
    if batch_feeds is None:
        batch_feeds = meta.get("eval_batch_feeds", 128)
    effective_data = {**(meta.get("data") or {}), **(data_cfg or {})}
    files = impression_files(split)
    if max_shards is not None:
        if max_shards < 1:
            raise ValueError("max_shards must be positive")
        files = files[:max_shards]
    model.to(dev)
    parts = []
    for path in files:
        block = read_feeds([path], split, data_cfg=effective_data, tabular_columns=meta.get("tabular_columns"))
        scores = score_block(model, block, batch_feeds, dev, amp, meta.get("attention_budget"))
        parts.append(block_frame(block).select("feed_id", "item_id").with_columns(pl.Series("score", scores)))
    return pl.concat(parts)
