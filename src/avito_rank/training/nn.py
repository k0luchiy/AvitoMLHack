"""Training the neural ranker (config key `nn`, H-006).

Streaming over raw train shards: DataLoader workers each read a shard (models/nn data), drop feeds
without positives, shuffle feeds and yield padded batches. Every `eval_every` optimiser steps the
full val is scored and passed to `Runner.evaluate` -- the same official NDCG and best-step
selection as the boosting runs; the best weights are kept and saved. Results, slices, bootstrap
against the baseline and the README block come from `runner.finish`.

    nn = dict(width=128, layers=2, heads=4, dropout=0.1, candidate_attention=True, loss="listwise_softmax",
              lr=1e-3, weight_decay=1e-4, warmup=500, max_steps=30000, eval_every=1000, batch_feeds=64,
              neg_per_feed=0, train_files=0, workers=4, device="cuda", amp=True)
"""
import copy
import json
import time
from pathlib import Path

import numpy as np
import polars as pl
import torch
from loguru import logger
from torch.nn import functional as F
from torch.utils.data import DataLoader, IterableDataset, get_worker_info

from .. import losses as _losses  # noqa: F401  (registers losses)
from ..core.config import Config
from ..core.registry import HOOKS, LOSSES
from ..loaders.reader import impression_files
from ..nn.data import CANDIDATE, HISTORY, FeedBlock, collate, read_feeds
from ..nn.model import NNRanker
from .runner import Runner, finish, prepare_run

DEFAULTS = dict(width=128, layers=2, heads=4, dropout=0.1, candidate_attention=True, loss="listwise_softmax",
                multitask=False, prob_weight=0.1,
                lr=1e-3, weight_decay=1e-4, warmup=500, max_steps=30000, eval_every=1000, batch_feeds=64,
                eval_batch_feeds=128, neg_per_feed=0, train_files=0, workers=4, device="cuda", amp=True,
                grad_clip=1.0)
MODEL_KEYS = ("width", "layers", "heads", "dropout", "candidate_attention", "multitask")
N_INPUTS = len(CANDIDATE) - 1 + 1 + len(HISTORY)  # candidate fields without item_id, user embedding, history


def nn_config(cfg: Config) -> dict:
    unknown = set(cfg.nn) - set(DEFAULTS)
    if unknown:
        raise ValueError(f"nn: unknown keys {sorted(unknown)}")
    return {**DEFAULTS, **dict(cfg.nn)}


def to_device(batch: dict, device) -> dict:
    return {k: torch.as_tensor(v).to(device, non_blocking=True) for k, v in batch.items() if k != "rows"}


class TrainFeeds(IterableDataset):
    """Endless stream of train batches; shards are split between workers, reshuffled every pass."""

    def __init__(self, paths: list[Path], batch_feeds: int, neg_per_feed: int, seed: int):
        self.paths, self.batch_feeds, self.neg_per_feed, self.seed = paths, batch_feeds, neg_per_feed, seed

    def __iter__(self):
        info = get_worker_info()
        worker, workers = (info.id, info.num_workers) if info else (0, 1)
        rng = np.random.default_rng(self.seed + 1000 * worker)
        mine = self.paths[worker::workers]
        while True:
            for path in rng.permutation(mine):
                block = read_feeds([Path(path)], "train")
                positives = np.add.reduceat(block.target.astype(np.int64), block.c_off[:-1])
                feeds = rng.permutation(np.flatnonzero(positives > 0))
                for start in range(0, len(feeds) - self.batch_feeds + 1, self.batch_feeds):
                    yield collate(block, feeds[start:start + self.batch_feeds], self.neg_per_feed, rng)


@torch.inference_mode()
def score_block(model: NNRanker, block: FeedBlock, batch_feeds: int, device, amp: bool) -> np.ndarray:
    """Scores of every candidate row of the block (in block row order)."""
    model.eval()
    scores = np.zeros(len(block.item_id), np.float32)
    order = np.argsort(block.sizes, kind="stable")  # similar sizes together: less padding
    for start in range(0, len(order), batch_feeds):
        batch = collate(block, order[start:start + batch_feeds])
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


def build_model(params: dict) -> NNRanker:
    return NNRanker(**{k: params[k] for k in MODEL_KEYS})


def train_nn(cfg: Config) -> dict:
    params = nn_config(cfg)
    out, sink, seed = prepare_run(cfg)
    torch.manual_seed(seed)
    device = torch.device(params["device"] if torch.cuda.is_available() or params["device"] == "cpu" else "cpu")
    amp = bool(params["amp"]) and device.type == "cuda"

    started = time.time()
    val = read_feeds(impression_files("val"), "val")
    val_frame = block_frame(val)
    logger.info(f"val: {len(val)} feeds, {len(val_frame)} candidates, embedding table {val.table.shape}, "
                f"{time.time() - started:.0f}s")
    runner = Runner(cfg, out, None, val.target.astype(np.int8), val_frame["feed_id"].to_numpy(),
                    [HOOKS.build(h) for h in cfg.hooks])

    files = impression_files("train")
    if params["train_files"]:
        files = files[: params["train_files"]]
    stream = TrainFeeds(files, params["batch_feeds"], params["neg_per_feed"], seed)
    loader = DataLoader(stream, batch_size=None, num_workers=params["workers"], pin_memory=device.type == "cuda",
                        prefetch_factor=4 if params["workers"] else None, persistent_workers=bool(params["workers"]),
                        # fork after polars started its thread pool deadlocks the workers
                        multiprocessing_context="spawn" if params["workers"] else None)

    model = build_model(params).to(device)
    loss_fn = LOSSES.build({"type": params["loss"]})
    optimizer = torch.optim.AdamW(model.parameters(), lr=params["lr"], weight_decay=params["weight_decay"])
    total = params["max_steps"]
    warmup = max(1, params["warmup"])

    def lr_lambda(step):  # linear warmup, cosine decay to 5%
        if step < warmup:
            return (step + 1) / warmup
        progress = min(1.0, (step - warmup) / max(1, total - warmup))
        return 0.05 + 0.95 * 0.5 * (1 + np.cos(np.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    n_params = sum(p.numel() for p in model.parameters())
    logger.info(f"nn: {n_params / 1e6:.2f}M parameters, device {device}, {len(files)} train shards, {params}")
    for hook in runner.hooks:
        hook.before_run(runner)

    best_state, feeds_seen, rows_seen, running = None, 0, 0, []
    fit_started = time.time()
    model.train()
    for step, batch in enumerate(loader, start=1):
        batch = to_device(batch, device)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp):
            if params["multitask"]:
                scores, probability_logits = model(batch, return_prob=True)
            else:
                scores = model(batch)
        loss = loss_fn(scores.float(), batch["target"], batch["c_pad"])
        if params["multitask"]:
            keep = ~batch["c_pad"]
            bce = F.binary_cross_entropy_with_logits(
                probability_logits[keep].float(), batch["target"][keep].float()
            )
            loss = loss + params["prob_weight"] * bce
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), params["grad_clip"])
        optimizer.step()
        scheduler.step()
        feeds_seen += batch["c_pad"].shape[0]
        rows_seen += int((~batch["c_pad"]).sum())
        running.append(loss.item())

        if step % params["eval_every"] == 0 or step == total:
            logger.info(f"step {step}: train loss {np.mean(running):.4f}, lr {scheduler.get_last_lr()[0]:.2e}, "
                        f"{feeds_seen} feeds, {time.time() - fit_started:.0f}s")
            running = []
            previous = runner.best["step"]
            runner.evaluate(step, lambda _: score_block(model, val, params["eval_batch_feeds"], device, amp))
            if runner.best["step"] != previous:
                best_state = copy.deepcopy({k: v.detach().cpu() for k, v in model.state_dict().items()})
            model.train()
            if runner.should_stop:
                break
        if step >= total:
            break

    if params["multitask"]:
        if best_state is not None:
            model.load_state_dict(best_state)
        probability = probability_block(model, val, params["eval_batch_feeds"], device, amp)
        block_frame(val).select("feed_id", "item_id").with_columns(
            pl.Series("probability", probability)
        ).write_parquet(out / "prob_pred.parquet")

    def save(folder: Path):
        folder.mkdir(parents=True, exist_ok=True)
        torch.save(best_state, folder / "model.pt")
        meta = {"type": "nn_ranker", "params": {k: params[k] for k in MODEL_KEYS}, "best_step": runner.best["step"]}
        (folder / "model.json").write_text(json.dumps(meta, indent=1))

    # feeds/rows: what the model has seen (with repeats over passes); n_features: raw input fields
    train_info = {"feeds": feeds_seen, "rows": rows_seen, "shards": len(files), "parameters": n_params}
    finish(cfg, out, runner, val_frame, train_info, N_INPUTS, time.time() - fit_started, save, None)
    logger.remove(sink)
    return runner.results


def predict_nn(model_dir: Path, split: str, device: str = "cuda", batch_feeds: int = 128) -> pl.DataFrame:
    """feed_id, item_id, score for every candidate of the split (shard by shard)."""
    meta = json.loads((model_dir / "model.json").read_text())
    model = NNRanker(**meta["params"])
    model.load_state_dict(torch.load(model_dir / "model.pt", map_location="cpu", weights_only=True))
    dev = torch.device(device if torch.cuda.is_available() else "cpu")
    model.to(dev)
    parts = []
    for path in impression_files(split):
        block = read_feeds([path], split)
        scores = score_block(model, block, batch_feeds, dev, dev.type == "cuda")
        parts.append(block_frame(block).select("feed_id", "item_id").with_columns(pl.Series("score", scores)))
    return pl.concat(parts)
