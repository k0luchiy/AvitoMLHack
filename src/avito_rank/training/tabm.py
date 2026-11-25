"""Training a TabM + PLE tabular ranker (config key `tabm`, H-064).

Reuses the GBDT table (`features/tabular.load_table`): the same train window, rows after
negative sampling and in-feed context. The model is a smooth family for blending, not a
replacement of the GBDT. One `listwise_softmax` loss per adapter, averaged over k;
the best official full-val NDCG selects the step, exactly as in the other models.

    tabm = dict(k=8, hidden=(256, 128), dropout=0.1, lr=1e-3, epochs=3,
                batch_feeds=64, eval_every=200, device="cuda", amp=True)
"""
import copy
import time
from pathlib import Path

import numpy as np
import polars as pl
import torch
from loguru import logger

from .. import losses as _losses  # noqa: F401  (registers losses)
from ..core.config import Config
from ..core.registry import HOOKS, LOSSES
from ..features.tabular import load_table
from ..nn.tabm import TabMRanker, fit_bins
from .runner import Runner, finish, prepare_run

DEFAULTS = dict(
    loss="listwise_softmax", k=8, hidden=(256, 128), dropout=0.1, cat_dim=16,
    lr=1e-3, weight_decay=1e-4, batch_feeds=64, epochs=3, eval_every=200,
    max_steps=0, device="cuda", amp=True, bins=16, bin_sample=200_000, grad_clip=1.0,
)


def tabm_config(cfg: Config) -> dict:
    unknown = set(cfg.tabm) - set(DEFAULTS)
    if unknown:
        raise ValueError(f"tabm: unknown keys {sorted(unknown)}")
    params = {**DEFAULTS, **dict(cfg.tabm)}
    params["hidden"] = tuple(int(v) for v in params["hidden"])
    for key in ("batch_feeds", "epochs", "eval_every", "bins"):
        if int(params[key]) < 1:
            raise ValueError(f"tabm.{key} must be positive")
    return params


class _Feeds:
    """Contiguous row ranges of a table sorted by feed_id."""

    def __init__(self, feed: np.ndarray):
        starts = np.r_[0, np.flatnonzero(feed[1:] != feed[:-1]) + 1]
        self.starts = starts
        self.sizes = np.diff(np.r_[starts, len(feed)])
        self.rows = [np.arange(start, start + size) for start, size in zip(self.starts, self.sizes)]

    def __len__(self) -> int:
        return len(self.sizes)


def _batches(rng, n: int, size: int):
    order = rng.permutation(n)
    for start in range(0, n, size):
        yield order[start:start + size]


def _padded(scores: torch.Tensor, target: torch.Tensor, feed_sizes: np.ndarray,
            pad_value: float = -1e9) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """[rows, k] scores -> [B, max_m, k] with a padding mask; targets/labels too."""
    max_m = int(feed_sizes.max())
    b, k = len(feed_sizes), scores.shape[1]
    out = torch.full((b, max_m, k), pad_value, dtype=scores.dtype, device=scores.device)
    labels = torch.zeros((b, max_m), dtype=torch.float32, device=scores.device)
    padding = torch.ones((b, max_m), dtype=torch.bool, device=scores.device)
    offset = 0
    for i, size in enumerate(feed_sizes):
        out[i, :size] = scores[offset:offset + size]
        labels[i, :size] = target[offset:offset + size]
        padding[i, :size] = False
        offset += size
    return out, labels, padding


def _fit_bins(X: np.ndarray, numeric_index: list[int], bins: int, sample: int,
              seed: int) -> list[np.ndarray]:
    rng = np.random.default_rng(seed)
    rows = rng.choice(len(X), min(sample, len(X)), replace=False)
    return [fit_bins(X[rows, column], bins) for column in numeric_index]


def _predict(model: TabMRanker, X: np.ndarray) -> np.ndarray:
    return model.predict(X)


def train_tabm(cfg: Config) -> dict:
    params = tabm_config(cfg)
    out, sink, seed = prepare_run(cfg)
    torch.manual_seed(seed)
    started = time.time()
    train = load_table("train", cfg.data, seed=seed, lean=True)
    X, y = train.X, train.y
    features = list(train.features)
    feed = train.frame["feed_id"].to_numpy()
    del train
    val = load_table("val", cfg.data)
    if val.features != features:
        raise ValueError(f"Feature mismatch train/val: {set(features) ^ set(val.features)}")
    val_X = val.X
    cat_index = features.index("category_id")
    numeric_index = [i for i in range(len(features)) if i != cat_index]
    bins = _fit_bins(X, numeric_index, int(params["bins"]), int(params["bin_sample"]), seed)
    model = TabMRanker(bins, n_numeric=len(numeric_index), k=int(params["k"]),
                       hidden=params["hidden"], dropout=float(params["dropout"]),
                       cat_dim=int(params["cat_dim"]), cat_index=cat_index,
                       numeric_index=numeric_index)
    model.features = features
    device = torch.device(params["device"] if torch.cuda.is_available() else "cpu")
    model.to(device)
    amp = bool(params["amp"]) and device.type == "cuda"
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(params["lr"]),
                                  weight_decay=float(params["weight_decay"]))
    loss_fn = LOSSES.build({"type": params["loss"]})
    runner = Runner(cfg, out, val_X, val.y, val.feed, [HOOKS.build(h) for h in cfg.hooks])
    for hook in runner.hooks:
        hook.before_run(runner)
    feeds = _Feeds(feed)
    logger.info(f"tabm: train {X.shape}, val {val.X.shape}, {len(features)} features, "
                f"k={model.k}, device={device}, {len(feeds)} train feeds")

    best_state = copy.deepcopy(model.state_dict())
    step, started_fit = 0, time.time()
    model.train()
    for epoch in range(int(params["epochs"])):
        rng = np.random.default_rng(seed + epoch)
        for batch in _batches(rng, len(feeds), int(params["batch_feeds"])):
            rows = np.concatenate([feeds.rows[i] for i in batch])
            x = torch.as_tensor(X[rows], dtype=torch.float32, device=device)
            labels = torch.as_tensor(y[rows], dtype=torch.float32, device=device)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp):
                scores = model.forward_all(x).float()  # [R, k]
            all_scores, all_labels, padding = _padded(scores, labels, feeds.sizes[batch])
            loss = sum(loss_fn(all_scores[:, :, a], all_labels, padding)
                       for a in range(model.k)) / model.k
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), float(params["grad_clip"]))
            optimizer.step()
            step += 1
            if step % 200 == 0:
                logger.info(f"tabm step {step}: loss {loss.item():.4f}, {time.time() - started_fit:.0f}s")
            if step % int(params["eval_every"]) == 0 or step == int(params["max_steps"]):
                previous = runner.best["step"]
                runner.evaluate(step, lambda data: _predict(model, data))
                if runner.best["step"] != previous:
                    best_state = copy.deepcopy(model.state_dict())
                model.train()
                if runner.should_stop:
                    break
            if int(params["max_steps"]) and step >= int(params["max_steps"]):
                break
        if runner.should_stop or (int(params["max_steps"]) and step >= int(params["max_steps"])):
            break

    model.load_state_dict(best_state)

    def save(folder: Path):
        model.save(folder, features)

    train_info = {"rows": len(y), "feeds": len(feeds), "positives": int(y.sum()),
                  "epochs": int(params["epochs"]), "steps": step, "k": model.k}
    finish(cfg, out, runner, val.frame, train_info, len(features), time.time() - started_fit,
           save, None)
    logger.remove(sink)
    return runner.results


def predict_tabm(model_dir: Path, split: str, data_cfg: dict) -> pl.DataFrame:
    model = TabMRanker.load(model_dir)
    table = load_table(split, data_cfg)
    X = table.frame.select(pl.col(model.features).cast(pl.Float32)).to_numpy()
    return table.keys.with_columns(pl.Series("score", model.predict(X)))
