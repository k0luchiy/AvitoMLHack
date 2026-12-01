"""Heterogeneous feed graph ranker (GNN-2 / v2+).

One graph per feed: a user node, up to 256 history nodes, up to 300 candidate nodes and
one node per category present in the feed. Edges are typed by node types
(U/H -> U/H, C -> everything, Cat -> H/C/Cat); attention logits get a learned edge bias
from cos(node_i, node_j), same-category and history recency. Everything is inductive:
nodes are built from content vectors and categorical codes, never from item/user IDs.
"""
import math

import torch
from torch import nn
from torch.nn import functional as F

from .components import (
    N_CATEGORIES,
    N_NUMERIC_FEATURES,
    N_SKIP_SCALARS,
    PiecewiseLinearEncoder,
    RMSNorm,
    SwiGLU,
    TabularEncoder,
    compute_feed_numeric_features,
    init_token_scales,
    normalize_feed_vectors,
    normalize_pointwise_mode,
)
from .data import FLOATS, MAX_HISTORY
from .model import N_CATEGORY, N_SOURCE, N_TYPE

USER, HISTORY, CANDIDATE, CATEGORY = 0, 1, 2, 3
N_TYPES = 4
_normalize_pointwise_mode = normalize_pointwise_mode


class GraphLayer(nn.Module):
    """Typed attention with cos / same-category / recency edge bias."""

    def __init__(self, width: int, heads: int, dropout: float = 0.1, pointwise=False,
                 typed_edge_bias: bool = False, modern_block: bool = False,
                 edge_dropout: float = 0.0):
        super().__init__()
        if width % heads:
            raise ValueError("width must be divisible by heads")
        if not 0.0 <= float(edge_dropout) <= 1.0:
            raise ValueError(f"edge_dropout must be in [0, 1], got {edge_dropout}")
        self.width, self.heads = width, heads
        self.edge_dropout = float(edge_dropout)
        self.head_dim = width // heads
        self.pointwise_mode = normalize_pointwise_mode(pointwise)
        self.typed_edge_bias = typed_edge_bias
        self.modern_block = modern_block

        self.qkv = nn.Linear(width, 3 * width)
        self.out = nn.Linear(width, width)
        self.dropout = nn.Dropout(dropout)

        if modern_block:
            self.norm1 = RMSNorm(width)
            self.norm2 = RMSNorm(width)
            self.q_norm = RMSNorm(self.head_dim)
            self.k_norm = RMSNorm(self.head_dim)
            self.ff = SwiGLU(width, dropout)
        else:
            self.norm1 = nn.LayerNorm(width)
            self.norm2 = nn.LayerNorm(width)
            self.q_norm = None
            self.k_norm = None
            self.ff = nn.Sequential(nn.Linear(width, 2 * width), nn.GELU(),
                                    nn.Dropout(dropout), nn.Linear(2 * width, width))

        if typed_edge_bias:
            self.bias_cos = nn.Parameter(torch.zeros(N_TYPES * N_TYPES, heads))
            self.bias_cat = nn.Parameter(torch.zeros(N_TYPES * N_TYPES, heads))
            self.bias_recency = nn.Parameter(torch.zeros(heads))
            # C->H edges: does the history event type/source matter, not just recency?
            self.bias_event = nn.Parameter(torch.zeros(N_TYPE, heads))
            self.bias_source = nn.Parameter(torch.zeros(N_SOURCE, heads))
        else:
            self.bias_cos = nn.Parameter(torch.zeros(heads))
            self.bias_cat = nn.Parameter(torch.zeros(heads))
            self.bias_recency = None
            self.bias_event = self.bias_source = None

    def _edge_bias(self, cos: torch.Tensor, same: torch.Tensor,
                   pair_type: torch.Tensor | None, recency_ch: torch.Tensor | None,
                   type_ranges: tuple[tuple[int, int], ...] | None = None,
                   hist_type: torch.Tensor | None = None,
                   hist_source: torch.Tensor | None = None) -> torch.Tensor:
        if self.typed_edge_bias and type_ranges is not None:
            # Blockwise construction: the 16 edge types are contiguous [U|H|C|Cat] slices,
            # so no [B, L, L] int64 gather / scatter-add is needed (that path was ~1400 ms/step).
            bias = cos.new_zeros((cos.shape[0], self.heads, cos.shape[1], cos.shape[2]))
            for ti, (qs, qe) in enumerate(type_ranges):
                for tj, (ks, ke) in enumerate(type_ranges):
                    idx = ti * N_TYPES + tj
                    bias[:, :, qs:qe, ks:ke] = (
                        self.bias_cos[idx].view(1, self.heads, 1, 1) * cos[:, None, qs:qe, ks:ke]
                        + self.bias_cat[idx].view(1, self.heads, 1, 1) * same[:, None, qs:qe, ks:ke]
                    )
            if recency_ch is not None:
                bias = bias + self.bias_recency[None, :, None, None] * recency_ch[:, None]
            c0, c1 = type_ranges[CANDIDATE]
            h0, h1 = type_ranges[HISTORY]
            if hist_type is not None:
                event = self.bias_event[hist_type.long().clamp(0, N_TYPE - 1)].transpose(1, 2)
                bias[:, :, c0:c1, h0:h1] = bias[:, :, c0:c1, h0:h1] + event[:, :, None, :]
            if hist_source is not None:
                source = self.bias_source[hist_source.long().clamp(0, N_SOURCE - 1)].transpose(1, 2)
                bias[:, :, c0:c1, h0:h1] = bias[:, :, c0:c1, h0:h1] + source[:, :, None, :]
            return bias
        if self.typed_edge_bias:  # legacy path without block boundaries
            w_cos = self.bias_cos[pair_type].permute(0, 3, 1, 2)
            w_cat = self.bias_cat[pair_type].permute(0, 3, 1, 2)
            bias = w_cos * cos[:, None] + w_cat * same[:, None]
            if recency_ch is not None:
                bias = bias + self.bias_recency[None, :, None, None] * recency_ch[:, None]
            return bias
        return (self.bias_cos[None, :, None, None] * cos[:, None]
                + self.bias_cat[None, :, None, None] * same[:, None])

    def _drop_edges(self, mask: torch.Tensor, type_ranges: tuple[tuple[int, int], ...]) -> torch.Tensor:
        """Drop U/H/C -> H edges at random, keeping at least the USER node for every query."""
        b, _, length, _ = mask.shape
        rows = torch.zeros(length, dtype=torch.bool, device=mask.device)
        for kind in (USER, HISTORY, CANDIDATE):
            start, end = type_ranges[kind]
            rows[start:end] = True
        h0, h1 = type_ranges[HISTORY]
        area = torch.zeros((1, 1, length, length), dtype=torch.bool, device=mask.device)
        area[:, :, rows.nonzero(as_tuple=False).squeeze(1), h0:h1] = True
        drop = (torch.rand((b, 1, length, length), device=mask.device) < self.edge_dropout) & area & ~mask
        dropped = mask | drop
        empty = dropped.all(-1, keepdim=True)
        user = torch.zeros(length, dtype=torch.bool, device=mask.device)
        user[type_ranges[USER][0]] = True
        return dropped & ~(empty & user.view(1, 1, 1, -1))

    def forward(self, x: torch.Tensor, cos: torch.Tensor, same: torch.Tensor,
                pair_type: torch.Tensor | None, recency_ch: torch.Tensor | None,
                mask: torch.Tensor, type_ranges: tuple[tuple[int, int], ...] | None = None,
                hist_type: torch.Tensor | None = None,
                hist_source: torch.Tensor | None = None) -> torch.Tensor:
        b, length, width = x.shape
        if self.training and self.edge_dropout > 0.0 and type_ranges is not None:
            mask = self._drop_edges(mask, type_ranges)
        h = self.norm1(x)
        q, k, v = self.qkv(h).chunk(3, dim=-1)
        q = q.view(b, length, self.heads, self.head_dim)
        k = k.view(b, length, self.heads, self.head_dim)
        v = v.view(b, length, self.heads, self.head_dim).transpose(1, 2)
        if self.q_norm is not None:
            q = self.q_norm(q)
            k = self.k_norm(k)
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)

        bias = self._edge_bias(cos, same, pair_type, recency_ch, type_ranges,
                               hist_type, hist_source)

        if self.pointwise_mode == "softmax":
            all_masked = mask.all(dim=-1, keepdim=True)
            attn_mask = bias.to(q.dtype).masked_fill(mask & ~all_masked, float("-inf"))
            message = F.scaled_dot_product_attention(
                q, k, v, attn_mask=attn_mask,
                dropout_p=self.dropout.p if self.training else 0.0,
            )
        else:
            scores = (q @ k.transpose(-1, -2)) / math.sqrt(self.head_dim) + bias.to(q.dtype)
            # Zero masked entries BEFORE activation so silu/softplus never sees -inf.
            safe_scores = scores.masked_fill(mask, 0.0)
            if self.pointwise_mode == "hstu":
                weights = F.silu(safe_scores).masked_fill(mask, 0.0)
                valid_count = (~mask).sum(-1, keepdim=True).clamp_min(1).to(weights.dtype)
                weights = weights / valid_count
            else:  # softplus
                weights = F.softplus(safe_scores).masked_fill(mask, 0.0)
                weights = weights / weights.sum(-1, keepdim=True).clamp_min(1e-6)
            weights = self.dropout(weights)
            message = weights @ v

        message = message.transpose(1, 2).contiguous().view(b, length, width)
        x = x + self.dropout(self.out(message))
        x = x + self.dropout(self.ff(self.norm2(x)))
        return x


class FeedGraphRanker(nn.Module):
    def __init__(self, width: int = 128, layers: int = 3, heads: int = 4, dropout: float = 0.1,
                 pointwise=False, candidate_attention: bool = True,
                 tabular_features: int = 0, tabular_norm: str = "none",
                 typed_edge_bias: bool = False, modern_block: bool = False,
                 fix_init: bool = False, collab_row_dropout: float = 0.0,
                 use_numeric_ple: bool = False, numeric_bins=None,
                 history_node_dropout: float = 0.0, graph_edge_dropout: float = 0.0,
                 graph_cat_dropout: float = 0.0, history_window: int | None = None,
                 history_self_attention: bool = True, cat_to_history: bool = True):
        super().__init__()
        if tabular_norm not in ("none", "log1p"):
            raise ValueError("tabular_norm must be 'none' or 'log1p'")
        if not 0.0 <= float(collab_row_dropout) <= 1.0:
            raise ValueError(f"collab_row_dropout must be in [0, 1], got {collab_row_dropout}")
        for name, value in (("history_node_dropout", history_node_dropout),
                            ("graph_edge_dropout", graph_edge_dropout),
                            ("graph_cat_dropout", graph_cat_dropout)):
            if not 0.0 <= float(value) <= 1.0:
                raise ValueError(f"{name} must be in [0, 1], got {value}")
        if history_window is not None and int(history_window) < 1:
            raise ValueError("history_window must be positive or None")
        normalize_pointwise_mode(pointwise)
        self.width = width
        self.candidate_attention = candidate_attention
        self.tabular_norm = tabular_norm
        self.typed_edge_bias = typed_edge_bias
        self.use_numeric_ple = use_numeric_ple
        self.history_node_dropout = float(history_node_dropout)
        self.graph_cat_dropout = float(graph_cat_dropout)
        self.history_window = None if history_window is None else int(history_window)
        self.history_self_attention = bool(history_self_attention)
        self.cat_to_history = bool(cat_to_history)

        self.item = nn.Linear(128, width, bias=not fix_init)
        self.user = nn.Linear(128, width, bias=not fix_init)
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

        if use_numeric_ple:
            self.numeric = PiecewiseLinearEncoder(N_NUMERIC_FEATURES, width, bins=numeric_bins)
        else:
            self.numeric = None

        if tabular_features:
            self.tabular = (
                nn.Linear(tabular_features, width) if tabular_norm == "none"
                else TabularEncoder(tabular_features, width, row_dropout=collab_row_dropout)
            )
        else:
            self.tabular = None

        self.layers = nn.ModuleList(
            GraphLayer(width, heads, dropout, pointwise,
                       typed_edge_bias=typed_edge_bias, modern_block=modern_block,
                       edge_dropout=graph_edge_dropout)
            for _ in range(layers)
        )
        self.norm = RMSNorm(width) if modern_block else nn.LayerNorm(width)
        score_in = width + (N_SKIP_SCALARS if use_numeric_ple else 0)
        self.score = nn.Sequential(nn.Linear(score_in, width), nn.GELU(), nn.Linear(width, 1))

        if fix_init:
            init_token_scales(
                self.item, self.user,
                (self.category, self.event_type, self.event_source, self.recency,
                 self.type_emb, self.cat_token, self.feed_length, self.history_length,
                 self.missing),
            )

    @staticmethod
    def _one_hot(category: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        valid_cat = valid & (category >= 0) & (category < N_CATEGORIES)
        hot = F.one_hot(category.clamp(0, N_CATEGORIES - 1).long(), N_CATEGORIES).float()
        return hot * valid_cat[..., None].float()

    def forward(self, batch: dict) -> torch.Tensor:
        c_pad, h_pad = batch["c_pad"], batch["h_pad"]
        b, c_len = c_pad.shape
        h_len = h_pad.shape[1]
        device = c_pad.device

        if self.training and self.history_node_dropout > 0.0 and h_len:
            keep = torch.rand(h_pad.shape, device=device) >= self.history_node_dropout
            dropped = h_pad | ~keep
            lost = (~h_pad).any(1, keepdim=True) & dropped.all(1, keepdim=True)
            if lost.any():
                newest = (~h_pad).float().argmax(1, keepdim=True)
                restore = torch.zeros_like(dropped).scatter(1, newest, True) & lost
                dropped = dropped & ~restore
            h_pad = dropped

        c_emb, h_emb, user = normalize_feed_vectors(batch)

        c_count = (~c_pad).sum(1).clamp(max=300)
        h_count = (~h_pad).sum(1).clamp(max=MAX_HISTORY)
        c_tokens = (
            self.item(c_emb)
            + self.category((batch["category"] + 128).clamp(0, N_CATEGORY - 1))
            + self.missing(batch["c_missing"].long().clamp(0, 1))
            + self.floats(torch.nan_to_num(batch["floats"].float(), nan=0.0, posinf=0.0, neginf=0.0))
            + self.feed_length(c_count)[:, None]
        )
        skip_scalars = None
        if self.numeric is not None:
            numeric, skip_scalars = compute_feed_numeric_features(batch, c_emb, user, h_emb)
            c_tokens = c_tokens + self.numeric(numeric)

        if self.tabular is not None:
            tabular = batch["tabular"].float()
            if self.tabular_norm == "log1p":
                c_tokens = c_tokens + self.tabular(tabular)
            else:
                c_tokens = c_tokens + self.tabular(
                    torch.nan_to_num(tabular, nan=0.0, posinf=0.0, neginf=0.0)
                )

        positions = ((~h_pad).cumsum(1) - 1).clamp(0, MAX_HISTORY - 1)
        h_tokens = (
            self.item(h_emb)
            + self.category((batch["h_category"] + 128).clamp(0, N_CATEGORY - 1))
            + self.event_type(batch["h_type"].clamp(0, N_TYPE - 1))
            + self.event_source(batch["h_source"].clamp(0, N_SOURCE - 1))
            + self.recency(positions)
            + self.missing(batch["h_missing"].long().clamp(0, 1))
        )
        u_token = self.user(user)[:, None] + self.history_length(h_count)[:, None]
        cats = torch.arange(N_CATEGORIES, device=device)
        cat_tokens = self.cat_token(cats)[None].expand(b, -1, -1)

        c_valid = ~c_pad
        h_valid = ~h_pad
        h_hot = self._one_hot(batch["h_category"], h_valid)
        c_hot = self._one_hot(batch["category"], c_valid)
        cat_hot = F.one_hot(cats, N_CATEGORIES).float()[None].expand(b, -1, -1)
        cat_present = (h_hot.sum(1) + c_hot.sum(1)) > 0
        if self.training and self.graph_cat_dropout > 0.0:
            had_cat = cat_present.any(1, keepdim=True)
            kept = cat_present & (torch.rand(cat_present.shape, device=device) >= self.graph_cat_dropout)
            lost = had_cat & ~kept.any(1, keepdim=True)
            if lost.any():
                first = cat_present.float().argmax(1, keepdim=True)
                restore = torch.zeros_like(kept).scatter(1, first, True) & lost
                kept = kept | restore
            cat_present = kept

        x = torch.cat([u_token, h_tokens, c_tokens, cat_tokens], dim=1)
        node_type = torch.cat([
            torch.zeros(b, 1, dtype=torch.long, device=device),
            torch.ones(b, h_len, dtype=torch.long, device=device),
            torch.full((b, c_len), CANDIDATE, dtype=torch.long, device=device),
            torch.full((b, N_CATEGORIES), CATEGORY, dtype=torch.long, device=device),
        ], dim=1)
        node_mask = torch.cat([
            torch.ones(b, 1, dtype=torch.bool, device=device), h_valid, c_valid, cat_present
        ], dim=1)
        x = x + self.type_emb(node_type)

        with torch.autocast(device_type=device.type, enabled=False):
            emb = torch.cat([
                user[:, None], h_emb, c_emb,
                torch.zeros(b, N_CATEGORIES, 128, device=device),
            ], dim=1)
            one_hot = torch.cat([
                torch.zeros(b, 1, N_CATEGORIES, device=device), h_hot, c_hot, cat_hot,
            ], dim=1)
            cos = emb @ emb.transpose(-1, -2)
            same = one_hot @ one_hot.transpose(-1, -2)

        rule = torch.tensor([
            [True, True, False, False],
            [True, True, False, False],
            [True, True, True, True],
            [False, True, True, True],
        ], device=device)
        allowed = rule[node_type[:, :, None], node_type[:, None, :]]
        eye = torch.eye(allowed.shape[1], dtype=torch.bool, device=device)
        allowed = allowed | eye
        if not self.candidate_attention:
            is_c = node_type == CANDIDATE
            allowed = allowed & ~(is_c[:, :, None] & is_c[:, None, :] & ~eye)

        padding = ~node_mask
        mask = (~allowed)[:, None, :, :] | padding[:, None, None, :]
        h0, h1 = 1, 1 + h_len
        c0, c1 = h1, h1 + c_len
        cat0 = c1
        if not self.history_self_attention and h_len:
            mask[:, :, h0:h1, h0:h1] = True
            self_loop = torch.diag_embed(~padding[:, h0:h1])
            mask[:, 0, h0:h1, h0:h1] = mask[:, 0, h0:h1, h0:h1] & ~self_loop
        if not self.cat_to_history and h_len:
            mask[:, :, cat0:, h0:h1] = True
        if self.history_window is not None and h_len:
            older = positions >= int(self.history_window)
            mask[:, :, c0:c1, h0:h1] = mask[:, :, c0:c1, h0:h1] | older[:, None, None, :]
        # Padded queries attend only to the always-present USER node (index 0) -> zero NaN risk.
        mask = mask.masked_fill(padding[:, None, :, None], True)
        mask[:, :, :, 0] = torch.where(padding[:, None, :], False, mask[:, :, :, 0])

        type_ranges = ((0, 1), (h0, h1), (c0, c1), (cat0, x.shape[1]))
        pair_type = None  # blockwise typed bias does not need the [B, L, L] int64 map
        recency_ch = None
        hist_type = hist_source = None
        if self.typed_edge_bias and h_len > 0:
            recency_ch = cos.new_zeros(cos.shape)
            rec_norm = (torch.log1p(positions.float()) / math.log(MAX_HISTORY + 1)).masked_fill(h_pad, 0.0)
            recency_ch[:, 1 + h_len:1 + h_len + c_len, 1:1 + h_len] = rec_norm[:, None, :].expand(-1, c_len, -1)
            hist_type = batch["h_type"]
            hist_source = batch["h_source"]

        for layer in self.layers:
            x = layer(x, cos, same, pair_type, recency_ch, mask, type_ranges,
                      hist_type, hist_source)
        x = self.norm(x)
        candidates = x[:, 1 + h_len:1 + h_len + c_len]
        if skip_scalars is not None:
            candidates = torch.cat([candidates, skip_scalars.to(candidates.dtype)], dim=-1)
        return self.score(candidates).squeeze(-1)
