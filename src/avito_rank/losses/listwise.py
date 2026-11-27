"""Losses over padded feeds: scores/targets [B, N], padding mask [B, N] (True = pad).
Feeds always contain at least one positive in train/val, so listwise losses are defined."""
import torch
from torch import nn
from torch.nn import functional as F

from ..core.registry import LOSSES

NEG_INF = -1e9


@LOSSES.register("listmle")
class ListMLE(nn.Module):
    """Plackett-Luce likelihood of a target-consistent order (positives first, ties
    broken randomly each call). Vectorised with a reversed logcumsumexp, no loops."""

    def forward(self, scores, targets, padding):
        noise = torch.rand_like(scores)
        keys = torch.where(padding, torch.full_like(scores, -2.0), targets.float() + 0.5 * noise)
        order = keys.argsort(dim=1, descending=True)
        s = scores.gather(1, order)
        pad = padding.gather(1, order)
        s = s.masked_fill(pad, NEG_INF)
        tail_lse = torch.logcumsumexp(s.flip(1), dim=1).flip(1)
        nll = (tail_lse - s).masked_fill(pad, 0.0)
        return nll.sum(1).div((~padding).sum(1).clamp(min=1)).mean()


@LOSSES.register("listmle_pos")
class ListMLEPos(nn.Module):
    """Plackett–Luce loss up to the last positive, averaged over positives per feed."""

    def forward(self, scores, targets, padding):
        positive = (targets > 0) & ~padding
        # Randomise positive ties. Negative order never enters a likelihood term.
        keys = positive.float() + torch.rand_like(scores, dtype=torch.float32)
        order = keys.masked_fill(padding, -1.0).argsort(dim=1, descending=True)
        logits = scores.float().gather(1, order).masked_fill(padding.gather(1, order), NEG_INF)
        tail_lse = torch.logcumsumexp(logits.flip(1), dim=1).flip(1)
        nll = (tail_lse - logits).masked_fill(~positive.gather(1, order), 0.0)
        return (nll.sum(1) / positive.sum(1).clamp(min=1)).mean()


@LOSSES.register("listwise_softmax")
class ListwiseSoftmax(nn.Module):
    """Cross-entropy between softmax(scores) and the normalised target distribution (ListNet-style)."""

    def forward(self, scores, targets, padding):
        logits = scores.masked_fill(padding, NEG_INF)
        dist = targets.float().masked_fill(padding, 0.0)
        dist = dist / dist.sum(1, keepdim=True).clamp(min=1e-9)
        return -(dist * F.log_softmax(logits, dim=1)).sum(1).mean()


@LOSSES.register("bce")
class MaskedBCE(nn.Module):
    def forward(self, scores, targets, padding):
        keep = ~padding
        return F.binary_cross_entropy_with_logits(scores[keep], targets[keep].float())


@LOSSES.register("lambda_ndcg")
class LambdaNDCGLoss(nn.Module):
    """Pairwise logistic surrogate weighted by detached |Delta NDCG| per (pos, neg) pair."""

    def __init__(self, temperature: float = 1.0, norm_by_log_n: bool = True):
        super().__init__()
        self.temperature = float(temperature)
        self.norm_by_log_n = bool(norm_by_log_n)

    def forward(self, scores: torch.Tensor, targets: torch.Tensor, padding: torch.Tensor) -> torch.Tensor:
        scores = scores.float().masked_fill(padding, 0.0)
        valid = ~padding
        pos = (targets > 0) & valid
        neg = (targets <= 0) & valid

        detached = scores.detach().masked_fill(padding, float("-inf"))
        order = detached.argsort(dim=1, descending=True)
        ranks = torch.empty_like(order)
        ranks.scatter_(1, order, torch.arange(scores.shape[1], device=scores.device).expand_as(order))
        discounts = 1.0 / torch.log2(ranks.float() + 2.0)

        n_pos = pos.sum(dim=1)
        ideal_disc = 1.0 / torch.log2(
            torch.arange(scores.shape[1], device=scores.device, dtype=torch.float32) + 2.0
        )
        ideal_cum = torch.cumsum(ideal_disc, dim=0)
        idcg = torch.where(
            n_pos > 0,
            ideal_cum[(n_pos - 1).clamp(min=0)],
            torch.ones_like(n_pos, dtype=torch.float32),
        )

        pair_mask = pos[:, :, None] & neg[:, None, :]
        delta_ndcg = (discounts[:, :, None] - discounts[:, None, :]).abs() / idcg[:, None, None]
        diff = (scores[:, :, None] - scores[:, None, :]) / self.temperature
        pair_loss = (F.softplus(-diff) * delta_ndcg).masked_fill(~pair_mask, 0.0)

        denom = n_pos.clamp(min=1).float()
        if self.norm_by_log_n:
            denom = denom * torch.log2(valid.sum(dim=1).clamp(min=1).float() + 1.0)
        feed_loss = pair_loss.sum(dim=(1, 2)) / denom
        has_pairs = pair_mask.any(dim=(1, 2))
        return feed_loss[has_pairs].mean() if has_pairs.any() else scores.sum() * 0.0


@LOSSES.register("listwise_lambda_ndcg")
class HybridListwiseLambdaNDCG(nn.Module):
    """ListwiseSoftmax + lambda_weight * LambdaNDCG (stable start + sharp top-30 and n_pos=1)."""

    def __init__(self, lambda_weight: float = 0.5, temperature: float = 1.0):
        super().__init__()
        self.listwise = ListwiseSoftmax()
        self.lambda_ndcg = LambdaNDCGLoss(temperature=temperature, norm_by_log_n=True)
        self.lambda_weight = float(lambda_weight)

    def forward(self, scores: torch.Tensor, targets: torch.Tensor, padding: torch.Tensor) -> torch.Tensor:
        scores_f = scores.float()
        return self.listwise(scores_f, targets, padding) + self.lambda_weight * self.lambda_ndcg(
            scores_f, targets, padding
        )
