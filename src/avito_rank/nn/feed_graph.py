"""Heterogeneous feed graph ranker (GNN-2).

One graph per feed: a user node, up to 256 history nodes, up to 300 candidate nodes and
one node per category present in the feed. Edges are typed by node types
(U/H -> U/H, C -> everything, Cat -> H/C/Cat); attention logits get a learned edge bias
from cos(node_i, node_j) and same-category. Everything is inductive: nodes are built from
content vectors and categorical codes, never from item/user IDs.
"""
import torch
from torch import nn
from torch.nn import functional as F

from .data import FLOATS, MAX_HISTORY
from .model import N_CATEGORY, N_SOURCE, N_TYPE

USER, HISTORY, CANDIDATE, CATEGORY = 0, 1, 2, 3
N_TYPES = 4
N_CATEGORIES = 54  # category ids 0..53


class TabularEncoder(nn.Module):
    """Signed log1p + explicit missing mask + 2-layer MLP for heavy-tailed tabular features.

    The branch is zero-initialised at the output, so a v2 model starts from the same
    predictions as the content-only graph and learns how much table signal to add.
    """

    def __init__(self, features: int, width: int):
        super().__init__()
        self.input = nn.Sequential(nn.Linear(features * 2, width), nn.LayerNorm(width), nn.GELU())
        self.output = nn.Linear(width, width)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        missing = ~torch.isfinite(values)
        values = torch.nan_to_num(values, nan=0.0, posinf=0.0, neginf=0.0)
        values = values.sign() * torch.log1p(values.abs())
        return self.output(self.input(torch.cat([values, missing.float()], dim=-1)))


class GraphLayer(nn.Module):
    """Typed attention with a cos/same-category bias added to the logits."""

    def __init__(self, width: int, heads: int, dropout: float = 0.1, pointwise: bool = False):
        super().__init__()
        if width % heads:
            raise ValueError("width must be divisible by heads")
        self.width, self.heads = width, heads
        self.pointwise = pointwise
        self.qkv = nn.Linear(width, 3 * width)
        self.out = nn.Linear(width, width)
        self.norm1 = nn.LayerNorm(width)
        self.norm2 = nn.LayerNorm(width)
        self.ff = nn.Sequential(nn.Linear(width, 2 * width), nn.GELU(),
                                nn.Dropout(dropout), nn.Linear(2 * width, width))
        self.dropout = nn.Dropout(dropout)
        self.bias_cos = nn.Parameter(torch.zeros(heads))
        self.bias_cat = nn.Parameter(torch.zeros(heads))

    def forward(self, x: torch.Tensor, cos: torch.Tensor, same: torch.Tensor,
                allowed: torch.Tensor, padding: torch.Tensor) -> torch.Tensor:
        b, length, width = x.shape
        head = width // self.heads
        h = self.norm1(x)
        q, k, v = self.qkv(h).chunk(3, dim=-1)
        q = q.view(b, length, self.heads, head).transpose(1, 2)
        k = k.view(b, length, self.heads, head).transpose(1, 2)
        v = v.view(b, length, self.heads, head).transpose(1, 2)
        scores = q @ k.transpose(-1, -2) / head ** 0.5
        bias = (self.bias_cos[None, :, None, None] * cos[:, None]
                + self.bias_cat[None, :, None, None] * same[:, None])
        scores = scores + bias
        mask = (~allowed)[:, None, :, :] | padding[:, None, None, :]
        scores = scores.masked_fill(mask, -1e9)
        if self.pointwise:
            weights = F.silu(scores)
            weights = weights / weights.sum(-1, keepdim=True).clamp_min(1e-6)
        else:
            weights = F.softmax(scores, dim=-1)
        weights = self.dropout(weights)
        message = (weights @ v).transpose(1, 2).reshape(b, length, width)
        x = x + self.dropout(self.out(message))
        x = x + self.dropout(self.ff(self.norm2(x)))
        return x


class FeedGraphRanker(nn.Module):
    def __init__(self, width: int = 128, layers: int = 3, heads: int = 4, dropout: float = 0.1,
                 pointwise: bool = False, candidate_attention: bool = True,
                 tabular_features: int = 0, tabular_norm: str = "none"):
        super().__init__()
        if tabular_norm not in ("none", "log1p"):
            raise ValueError("tabular_norm must be 'none' or 'log1p'")
        self.item = nn.Linear(128, width)
        self.user = nn.Linear(128, width)
        self.category = nn.Embedding(N_CATEGORY, width)
        self.event_type = nn.Embedding(N_TYPE, width)
        self.event_source = nn.Embedding(N_SOURCE, width)
        self.recency = nn.Embedding(MAX_HISTORY, width)
        self.type_emb = nn.Embedding(N_TYPES, width)
        self.cat_token = nn.Embedding(N_CATEGORIES + 1, width)
        self.feed_length = nn.Embedding(301, width)
        self.history_length = nn.Embedding(MAX_HISTORY + 1, width)
        self.missing = nn.Embedding(2, width)
        self.floats = nn.Linear(len(FLOATS), width)
        self.tabular_norm = tabular_norm
        if tabular_features:
            self.tabular = (nn.Linear(tabular_features, width) if tabular_norm == "none"
                            else TabularEncoder(tabular_features, width))
        else:
            self.tabular = None
        self.layers = nn.ModuleList(
            GraphLayer(width, heads, dropout, pointwise) for _ in range(layers))
        self.norm = nn.LayerNorm(width)
        self.score = nn.Sequential(nn.Linear(width, width), nn.GELU(), nn.Linear(width, 1))
        self.candidate_attention = candidate_attention

    @staticmethod
    def _one_hot(category: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        hot = F.one_hot(category.clamp(0, N_CATEGORIES - 1), N_CATEGORIES).float()
        return hot * valid[..., None].float()

    def forward(self, batch: dict) -> torch.Tensor:
        c_pad, h_pad = batch["c_pad"], batch["h_pad"]
        b, c_len = c_pad.shape
        h_len = h_pad.shape[1]
        c_emb = F.normalize(torch.nan_to_num(batch["c_emb"].float()), dim=-1)
        c_emb = c_emb.masked_fill(batch["c_missing"].bool()[..., None], 0.0)
        h_emb = F.normalize(torch.nan_to_num(batch["h_emb"].float()), dim=-1)
        h_emb = h_emb.masked_fill((batch["h_missing"].bool() | h_pad)[..., None], 0.0)
        user = F.normalize(torch.nan_to_num(batch["user"].float()), dim=-1)

        c_count = (~c_pad).sum(1).clamp(max=300)
        h_count = (~h_pad).sum(1).clamp(max=MAX_HISTORY)
        c_tokens = (self.item(c_emb) + self.category((batch["category"] + 128).clamp(0, N_CATEGORY - 1))
                    + self.missing(batch["c_missing"].long().clamp(0, 1))
                    + self.floats(torch.nan_to_num(batch["floats"].float()))
                    + self.feed_length(c_count)[:, None])
        if self.tabular is not None:
            tabular = batch["tabular"].float()
            if self.tabular_norm == "log1p":
                c_tokens = c_tokens + self.tabular(tabular)
            else:
                c_tokens = c_tokens + self.tabular(torch.nan_to_num(tabular, nan=0.0, posinf=0.0, neginf=0.0))
        positions = ((~h_pad).cumsum(1) - 1).clamp(0, MAX_HISTORY - 1)
        h_tokens = (self.item(h_emb) + self.category((batch["h_category"] + 128).clamp(0, N_CATEGORY - 1))
                    + self.event_type(batch["h_type"].clamp(0, N_TYPE - 1))
                    + self.event_source(batch["h_source"].clamp(0, N_SOURCE - 1))
                    + self.recency(positions) + self.missing(batch["h_missing"].long().clamp(0, 1)))
        u_token = self.user(user)[:, None] + self.history_length(h_count)[:, None]
        cats = torch.arange(N_CATEGORIES, device=c_pad.device)
        cat_tokens = self.cat_token(cats)[None].expand(b, -1, -1)

        c_valid = ~c_pad
        h_valid = ~h_pad
        h_hot = self._one_hot(batch["h_category"], h_valid)
        c_hot = self._one_hot(batch["category"], c_valid)
        cat_hot = F.one_hot(cats, N_CATEGORIES).float()[None].expand(b, -1, -1)
        cat_present = (h_hot.sum(1) + c_hot.sum(1)) > 0

        x = torch.cat([u_token, h_tokens, c_tokens, cat_tokens], dim=1)
        node_type = torch.cat([
            torch.zeros(b, 1, dtype=torch.long, device=c_pad.device),
            torch.ones(b, h_len, dtype=torch.long, device=c_pad.device),
            torch.full((b, c_len), CANDIDATE, dtype=torch.long, device=c_pad.device),
            torch.full((b, N_CATEGORIES), CATEGORY, dtype=torch.long, device=c_pad.device),
        ], dim=1)
        node_mask = torch.cat([
            torch.ones(b, 1, dtype=torch.bool, device=c_pad.device), h_valid, c_valid, cat_present
        ], dim=1)
        x = x + self.type_emb(node_type)

        emb = torch.cat([user[:, None], h_emb, c_emb,
                         torch.zeros(b, N_CATEGORIES, 128, device=c_pad.device)], dim=1)
        one_hot = torch.cat([torch.zeros(b, 1, N_CATEGORIES, device=c_pad.device), h_hot, c_hot,
                             cat_hot], dim=1)
        cos = emb @ emb.transpose(-1, -2)
        same = one_hot @ one_hot.transpose(-1, -2)

        rule = torch.tensor([
            [True, True, False, False],
            [True, True, False, False],
            [True, True, True, True],
            [False, True, True, True],
        ], device=c_pad.device)
        allowed = rule[node_type[:, :, None], node_type[:, None, :]]
        eye = torch.eye(allowed.shape[1], dtype=torch.bool, device=c_pad.device)
        allowed = allowed | eye
        if not self.candidate_attention:
            is_c = node_type == CANDIDATE
            allowed = allowed & ~(is_c[:, :, None] & is_c[:, None, :] & ~eye)

        padding = ~node_mask
        for layer in self.layers:
            x = layer(x, cos, same, allowed, padding)
        x = self.norm(x)
        candidates = x[:, 1 + h_len:1 + h_len + c_len]
        return self.score(candidates).squeeze(-1)
