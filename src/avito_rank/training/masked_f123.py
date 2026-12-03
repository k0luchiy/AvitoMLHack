"""Train-only reconstruction of masked personal features for Solo (H-090)."""

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from ..nn.data import FeedBlock, collate, feed_batches

FIELDS = ("f1", "f2", "f3")


@dataclass(frozen=True)
class MaskedF123:
    feed_mask_probability: float
    loss_weight: float
    holdout_fraction: float
    holdout_seed: int

    @classmethod
    def from_config(cls, cfg: dict | None) -> "MaskedF123 | None":
        if cfg is None or cfg.get("task") != "masked_f123":
            return None
        holdout = cfg["holdout"]
        if (
            tuple(cfg.get("fields", ())) != FIELDS
            or cfg.get("target") != "within_feed_percentile"
            or cfg.get("loss") != "mse"
            or holdout.get("unit") != "user_id"
        ):
            raise ValueError("masked_f123 requires f1–f3, percentile MSE and a user_id holdout")
        probability = float(cfg["feed_mask_probability"])
        weight = float(cfg["loss_weight"])
        fraction = float(holdout["fraction"])
        seed = int(holdout["seed"])
        if not 0.0 < probability <= 1.0:
            raise ValueError("masked_f123.feed_mask_probability must be in (0, 1]")
        if not np.isfinite(weight) or weight < 0:
            raise ValueError("masked_f123.loss_weight must be finite and nonnegative")
        if not 0.0 < fraction < 1.0 or not 0 <= seed < 2**64:
            raise ValueError("masked_f123 holdout needs a fraction in (0, 1) and a uint64 seed")
        return cls(probability, weight, fraction, seed)

    def holdout_users(self, user_id: np.ndarray) -> np.ndarray:
        """Stable user membership across shards and worker processes."""
        # SplitMix64 mixing uses intentional modular unsigned arithmetic.
        mixed = user_id.astype(np.uint64) + np.uint64(self.holdout_seed)
        mixed = (mixed ^ (mixed >> 30)) * np.uint64(0xBF58476D1CE4E5B9)
        mixed = (mixed ^ (mixed >> 27)) * np.uint64(0x94D049BB133111EB)
        mixed ^= mixed >> 31
        threshold = np.uint64(min(int(self.holdout_fraction * 2**64), 2**64 - 1))
        return (user_id > 0) & (mixed < threshold)

    def training_users(self, user_id: np.ndarray) -> np.ndarray:
        return ~self.holdout_users(user_id)

    def prepare(
        self, batch: dict, generator: torch.Generator | None = None, *, force_mask: bool = False,
    ) -> tuple[dict, torch.Tensor, torch.Tensor]:
        """Mask raw features before Solo computes any derived channels."""
        floats = batch["floats"]
        if force_mask:
            masked_feed = torch.ones(len(floats), dtype=torch.bool, device=floats.device)
        else:
            masked_feed = (
                torch.rand(len(floats), device=floats.device, generator=generator) < self.feed_mask_probability
            )
        return _mask_feeds(batch, masked_feed)


def _mask_feeds(batch: dict, masked_feed: torch.Tensor) -> tuple[dict, torch.Tensor, torch.Tensor]:
    if "tabular" in batch:
        raise ValueError("masked_f123 does not accept cached tabular features")
    floats = batch["floats"]
    fields = floats[..., :len(FIELDS)]
    valid = torch.isfinite(fields) & ~batch["c_pad"][..., None] & masked_feed[:, None, None]
    targets = within_feed_percentiles(fields, valid)
    masked = floats.clone()
    masked[..., :len(FIELDS)] = fields.masked_fill(masked_feed[:, None, None], float("nan"))
    return {**batch, "floats": masked}, targets, valid


def within_feed_percentiles(values: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    """Percentile by field within a feed, ignoring missing/padded rows and averaging ties."""
    values = values.transpose(1, 2)
    valid = valid.transpose(1, 2)
    ordered, order = values.masked_fill(~valid, float("inf")).sort(dim=-1)
    offsets = torch.arange(ordered.size(-1), device=values.device).view(1, 1, -1)
    separated = ordered[..., 1:] != ordered[..., :-1]
    boundary = torch.ones_like(ordered[..., :1], dtype=torch.bool)
    starts = torch.cat([boundary, separated], dim=-1)
    ends = torch.cat([separated, boundary], dim=-1)
    lower = torch.where(starts, offsets, 0).cummax(dim=-1).values
    upper = torch.where(ends, offsets, ordered.size(-1) - 1).flip(-1).cummin(dim=-1).values.flip(-1)
    counts = valid.sum(dim=-1, keepdim=True)
    midrank = (lower.float() + upper.float()) * 0.5
    percentiles = torch.where(counts == 1, 0.5, midrank / (counts - 1).clamp_min(1))
    return torch.zeros_like(percentiles).scatter_(-1, order, percentiles).masked_fill(~valid, 0).transpose(1, 2)


def attach_head(model: nn.Module) -> None:
    """Initialise after the common backbone without advancing the training RNG."""
    weight = model.item.weight
    cuda_devices = [weight.device.index] if weight.is_cuda else []
    with torch.random.fork_rng(devices=cuda_devices):
        model.f123_head = nn.Linear(model.item.out_features, len(FIELDS), device=weight.device)


def masked_squared_error(
    predicted: torch.Tensor, targets: torch.Tensor, valid: torch.Tensor,
) -> torch.Tensor:
    return (predicted.float() - targets).masked_fill(~valid, 0.0).square().sum()


def masked_mse(predicted: torch.Tensor, targets: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    return masked_squared_error(predicted, targets, valid) / valid.sum().clamp_min(1)


def _shuffle_users(user_ids: np.ndarray, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Permute contexts, using only recipient/donor pairs with distinct known users."""
    known = np.flatnonzero(user_ids > 0)
    if not len(known):
        return known, known
    rng = np.random.default_rng(seed)
    perm = rng.permutation(known)
    grouped = perm[np.argsort(user_ids[perm], kind="stable")]
    largest_group = np.unique(user_ids[grouped], return_counts=True)[1].max()
    donors = np.roll(grouped, -largest_group)
    distinct = user_ids[grouped] != user_ids[donors]
    return grouped[distinct], donors[distinct]


@torch.no_grad()
def restore_metrics(
    model: nn.Module,
    block: FeedBlock,
    device: torch.device,
    batch_feeds: int,
    attention_budget: int | None,
    seed: int,
) -> dict:
    """Compare reconstruction with the true and shuffled held-out user context."""
    if block.train_user_id is None:
        raise ValueError("masked_f123 diagnostic requires held-out user IDs")
    recipients, donors = _shuffle_users(block.train_user_id, seed)
    donor_for = dict(zip(recipients, donors))
    context_fields = ("user", "h_emb", "h_category", "h_type", "h_source", "h_missing", "h_pad")
    true_error = shuffled_error = 0.0
    valid_count = 0
    was_training = model.training
    model.eval()
    try:
        for feeds in feed_batches(block, recipients, batch_feeds, attention_budget):
            batch = {name: torch.as_tensor(value, device=device) for name, value in collate(block, feeds).items()}
            mask = torch.ones(len(feeds), dtype=torch.bool, device=device)
            masked, targets, valid = _mask_feeds(batch, mask)
            _, _, features = model(masked, return_candidate_features=True)
            true_error += float(masked_squared_error(model.f123_head(features), targets, valid))
            other_context = collate(block, np.array([donor_for[feed] for feed in feeds]))
            shuffled = {
                **masked,
                **{name: torch.as_tensor(other_context[name], device=device) for name in context_fields},
            }
            _, _, features = model(shuffled, return_candidate_features=True)
            shuffled_error += float(masked_squared_error(model.f123_head(features), targets, valid))
            valid_count += int(valid.sum())
    finally:
        model.train(was_training)
    return {
        "valid_count": valid_count,
        "mse": true_error / valid_count if valid_count else None,
        "shuffled_mse": shuffled_error / valid_count if valid_count else None,
    }
