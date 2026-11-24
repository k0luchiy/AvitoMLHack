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
