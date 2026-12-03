"""Train a temporary Solo head to predict returns to a previously seen item."""

import json
from dataclasses import dataclass

import numpy as np
import polars as pl
import torch
from scipy.stats import rankdata
from torch import nn
from torch.nn import functional as F

from ..core.config import Config
from ..features.item_stats import msk_timestamp
from ..loaders.embeddings import gather, load_embeddings
from ..loaders.reader import impression_files
from ..nn.data import MAX_HISTORY
from ..nn.model import N_CATEGORY, N_SOURCE, N_TYPE
from .runner import git_state, logger, prepare_run

_HISTORY = (
    "history__item_id",
    "history__item_id__embedding_idx",
    "history__category_id",
    "history__event_type",
    "history__event_source",
)
_TRANSFER = ("encoder", "item")


@dataclass
class Example:
    history: np.ndarray
    candidate: int
    category: int
    label: bool


def return_examples(
    history: np.ndarray, min_prefix: int, lookahead: int, max_prefix: int,
):
    """Yield first appearances in a newest-first feed. Later events provide labels only."""
    chronological = history[::-1]
    items = chronological[:, 0]
    seen: set[int] = set()
    for i, item in enumerate(items):
        if item <= 0 or item in seen:
            continue
        seen.add(item)
        if i < min_prefix or i + lookahead >= len(items) or chronological[i, 1] < 0:
            continue
        interrupted = False
        label = False
        for later in items[i + 1:i + 1 + lookahead]:
            if later == item and interrupted:
                label = True
                break
            if later > 0 and later != item:
                interrupted = True
        before = chronological[max(0, i - max_prefix):i][::-1]
        yield int(item), Example(before[:, 1:].copy(), int(chronological[i, 1]),
                                int(chronological[i, 2]), label)


def heldout_user(user: int, seed: int, fraction: float) -> bool:
    # Multiplicative mixing with a seed shift makes the split independent of shard order.
    bucket = ((user + seed) * 2654435761) & 0xFFFFFFFF
    return bucket < int(fraction * (1 << 32))


def read_examples(
    files, *, start: str | None, until: str, seed: int, holdout_fraction: float,
    min_prefix: int, lookahead: int, max_prefix: int, max_train: int, max_holdout: int,
) -> tuple[list[Example], list[Example]]:
    # Limits bound input memory independently of the shard count.
    rng = np.random.default_rng(seed)
    train: list[Example] = []
    holdout: list[Example] = []
    by_user_item: set[tuple[int, int]] = set()
    until_ts = msk_timestamp(until)
    start_ts = msk_timestamp(start) if start else None
    for index in rng.permutation(len(files)):
        frame = pl.read_parquet(files[index], columns=["timestamp", "user_id", *_HISTORY])
        predicate = (pl.col("timestamp") < until_ts) & (pl.col("user_id") > 0)
        if start_ts is not None:
            predicate &= pl.col("timestamp") >= start_ts
        for user, *columns in frame.filter(predicate).select("user_id", *_HISTORY).iter_rows():
            is_holdout = heldout_user(user, seed, holdout_fraction)
            output, limit = (holdout, max_holdout) if is_holdout else (train, max_train)
            if len(output) == limit:
                continue
            for item, example in return_examples(np.column_stack(columns), min_prefix, lookahead, max_prefix):
                key = (user, item)
                if key in by_user_item:
                    continue
                by_user_item.add(key)
                output.append(example)
                if len(output) == limit:
                    break
            if len(train) == max_train and len(holdout) == max_holdout:
                return train, holdout
    return train, holdout


def shuffle_labels(labels: np.ndarray, categories: np.ndarray, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    out = labels.copy()
    for category in np.unique(categories):
        mask = categories == category
        out[mask] = rng.permutation(labels[mask])
    return out


class RevisitHead(nn.Module):
    """Run the checkpoint's Solo history encoder with a zero user embedding."""

    def __init__(self, solo):
        super().__init__()
        self.solo = solo
        self.solo.requires_grad_(False)
        for name in _TRANSFER:
            getattr(solo, name).requires_grad_(True)
        self.head = nn.Sequential(
            nn.Linear(3 * solo.width, solo.width),
            nn.GELU(),
            nn.Linear(solo.width, 1),
        )

    def forward(self, history, category, event_type, event_source, missing, valid, candidate):
        model = self.solo
        history = F.normalize(history.float(), dim=-1)
        candidate = F.normalize(candidate.float(), dim=-1)
        length = valid.shape[1]
        count = valid.sum(1)
        positions = torch.arange(length, device=valid.device)[None, :]
        h_tokens = (
            model.item(history)
            + model.category((category + 128).clamp(0, N_CATEGORY - 1))
            + model.event_type(event_type.clamp(0, N_TYPE - 1))
            + model.event_source(event_source.clamp(0, N_SOURCE - 1))
            + model.recency(positions)
            + model.missing(missing.long())
            + model.type_emb.weight[1]
        )
        # The bias-free projection of a zero user vector is zero.
        u_token = model.history_length(count) + model.type_emb.weight[0]
        memory = torch.cat([u_token[:, None], h_tokens], dim=1)
        pad = F.pad(~valid, (1, 0), value=False)
        mask = pad[:, None, None, :].expand(-1, 1, length + 1, -1)
        mask = mask | pad[:, None, :, None]
        mask = mask.clone()
        mask[..., 0] = False
        with torch.autocast(device_type=history.device.type, enabled=False):
            embeddings = F.pad(history, (0, 0, 1, 0))
            hot = model._one_hot(category, valid)
            hot = F.pad(hot, (0, 0, 1, 0))
            cos = embeddings @ embeddings.transpose(-1, -2)
            same = hot @ hot.transpose(-1, -2)
        for layer in model.encoder:
            memory = layer(memory, cos, same, mask)
        context = memory[:, 0]
        item = model.item(candidate)
        return self.head(torch.cat([context, item, context * item], dim=-1)).squeeze(-1)


def _batch(examples: list[Example], table, device: torch.device) -> tuple:
    size = len(examples)
    length = max(len(row.history) for row in examples)
    fields = np.zeros((size, length, 4), dtype=np.int32)
    fields[..., 0] = -1
    valid = np.zeros((size, length), dtype=bool)
    for i, row in enumerate(examples):
        count = len(row.history)
        fields[i, :count] = row.history
        valid[i, :count] = True
    h, present = gather(table, fields[..., 0].reshape(-1))
    c, _ = gather(table, [row.candidate for row in examples])
    arrays = [h.reshape(size, length, -1), fields[..., 1], fields[..., 2], fields[..., 3],
              ~present.reshape(size, length), valid, c]
    return tuple(torch.from_numpy(array).to(device) for array in arrays)


def _metrics(labels: np.ndarray, logits: torch.Tensor) -> dict:
    loss = F.binary_cross_entropy_with_logits(logits.float(), torch.from_numpy(labels).float()).item()
    positives = int(labels.sum())
    negatives = len(labels) - positives
    auc = None
    if positives and negatives:
        ranks = rankdata(logits.float().numpy())
        auc = float((ranks[labels].sum() - positives * (positives + 1) / 2) / (positives * negatives))
    return {"holdout_logloss": loss, "holdout_auc": auc, "holdout_positives": positives}


def train_history_revisit(cfg: Config) -> dict:
    """Train on early train only and export a compatible Solo initialization."""
    from .nn import _resolve_init_weights, build_model

    options = cfg.auxiliary
    start, until = cfg.data.get("train_from"), cfg.data.get("train_until")
    if not until or (start and start >= until) or cfg.data.get("train_windows"):
        raise ValueError("history_revisit requires one bounded early train window")
    if until > "2026-09-17":
        raise ValueError("history_revisit train window must finish by 2026-09-17")
    if options.get("label_shuffle") not in (None, "within_category"):
        raise ValueError("history_revisit supports only within_category label shuffling")
    if (options.get("user_embedding") != "zero" or options.get("transfer_modules") != list(_TRANSFER)
            or not options.get("require_distinct_intervening_item")
            or not options.get("deduplicate_overlapping_user_histories")):
        raise ValueError("history_revisit requires zero-user, deduplicated context and Solo encoder/item transfer")
    prefix = int(options.min_prefix_events)
    limit = int(options.get("max_prefix_events", 64))
    lookahead = int(options.lookahead_events)
    fraction = float(options.user_holdout_fraction)
    steps, batch_size = int(cfg.nn.max_steps), int(cfg.nn.batch_feeds)
    batch_size = min(batch_size, int(options.get("batch_examples", 128)))
    max_train = int(options.get("max_train_examples", 120_000))
    max_holdout = int(options.get("max_holdout_examples", 8_192))
    if not (1 <= prefix <= limit <= MAX_HISTORY and lookahead >= 2 and 0 < fraction < 1
            and min(steps, batch_size, max_train, max_holdout) >= 1):
        raise ValueError("invalid history_revisit sample limits or training budget")

    checkpoint = _resolve_init_weights(cfg.nn.init_weights)
    if checkpoint is None:
        raise ValueError("history_revisit requires a Solo checkpoint")
    meta = json.loads(checkpoint.with_name("model.json").read_text())
    source_until = (meta.get("data") or {}).get("train_until")
    if source_until and source_until > until:
        raise ValueError("history_revisit initialization extends past the train cutoff")
    if meta["params"].get("arch") != "solo_transformer":
        raise ValueError("history_revisit requires a Solo checkpoint")
    files = impression_files("train")
    if cfg.nn.train_files:
        files = files[:int(cfg.nn.train_files)]
    out, sink, seed = prepare_run(cfg)
    try:
        train, val = read_examples(
            files, start=start, until=until, seed=seed, holdout_fraction=fraction,
            min_prefix=prefix, lookahead=lookahead, max_prefix=limit, max_train=max_train,
            max_holdout=max_holdout,
        )
        labels = np.array([row.label for row in train], dtype=bool)
        val_labels = np.array([row.label for row in val], dtype=bool)
        if not (labels.any() and not labels.all() and val_labels.any() and not val_labels.all()):
            raise ValueError("history_revisit requires both outcomes in train and user holdout")
        logger.info(f"history_revisit: {len(train)} train examples and {len(val)} held-out examples")
        if options.label_shuffle:
            labels = shuffle_labels(labels, np.array([row.category for row in train]), seed)

        requested_device = str(cfg.nn.get("device", "cuda"))
        device = torch.device(
            requested_device if torch.cuda.is_available() or requested_device == "cpu" else "cpu"
        )
        torch.manual_seed(seed)
        solo = build_model(meta["params"])
        solo.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
        model = RevisitHead(solo).to(device)
        optimizer = torch.optim.AdamW(
            (parameter for parameter in model.parameters() if parameter.requires_grad),
            lr=float(cfg.nn.lr),
            weight_decay=float(cfg.nn.get("weight_decay", 0.05)),
        )
        rng = np.random.default_rng(seed)
        table = load_embeddings("train")
        model.train()
        running = 0.0
        for step in range(steps):
            indices = rng.choice(len(train), size=min(batch_size, len(train)), replace=False)
            tensors = _batch([train[i] for i in indices], table, device)
            target = torch.from_numpy(labels[indices]).to(device=device, dtype=torch.float32)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16,
                                enabled=device.type == "cuda" and bool(cfg.nn.get("amp", True))):
                loss = F.binary_cross_entropy_with_logits(model(*tensors), target)
            if not torch.isfinite(loss):
                raise RuntimeError(f"history_revisit loss is nonfinite at step {step + 1}")
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), float(cfg.nn.get("grad_clip", 1.0)))
            optimizer.step()
            running += loss.detach().item()
            if (step + 1) % 100 == 0:
                logger.info(f"history_revisit step {step + 1}/{steps}, loss={running / 100:.5f}")
                running = 0.0

        model.eval()
        with torch.no_grad():
            logits = torch.cat([
                model(*_batch(val[i:i + batch_size], table, device)).cpu()
                for i in range(0, len(val), batch_size)
            ])
        if not torch.isfinite(logits).all():
            raise RuntimeError("history_revisit produced nonfinite holdout scores")
        metrics = _metrics(val_labels, logits)
        results = {
            "experiment": cfg.experiment.id,
            "task": options.task,
            "steps": steps,
            "initialization": str(checkpoint),
            "train_examples": len(train),
            "holdout_examples": len(val),
            "git": git_state(),
            **metrics,
        }
        model_folder = out / "model"
        model_folder.mkdir(exist_ok=True)
        # Fine-tuning needs the original metadata to reuse Solo's numeric boundaries.
        (model_folder / "model.json").write_text(json.dumps({**meta, "history_revisit": results}, indent=2) + "\n")
        (out / "results.json").write_text(json.dumps(results, indent=2) + "\n")
        temp = model_folder / "model.pt.tmp"
        torch.save(solo.cpu().state_dict(), temp)
        temp.replace(model_folder / "model.pt")
        logger.info(f"history_revisit results: {results}")
        return results
    finally:
        logger.remove(sink)
