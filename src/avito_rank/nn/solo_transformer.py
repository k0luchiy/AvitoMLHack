"""Dual-stream intent-set SoloTransformerRanker.

Key mechanisms:
1. UserCandFusion: multi-subspace bilinear (c, u) + FiLM(u -> C) for strong history=0 ranking.
2. HistoryEncoder([U | H]) + DynamicIntentRouter (K learnable multi-interest slots).
3. SoftPairPooling + EventConditionedCrossLayer (C -> [U | K | H]) with (cos, same_cat,
   recency_bucket, h_type, h_source) edge biases and optional hybrid Softmax/HSTU heads.
4. DualScaleSetLayer (local intra-category heads + global feed heads) + SetNorm, replacing
   static 54 CATEGORY hub nodes without a single-vector bottleneck.
5. Disentangled two-stream scoring: s_content + coverage_gate * delta_collab, with
   aging-aware independent dropout of cf_*/it_*/gd1_* and on-the-fly _dm/_rk recomputation.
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
    compute_feed_numeric_features,
    init_token_scales,
    normalize_feed_vectors,
)
from .data import FLOATS, MAX_HISTORY
from .decoupled import DecoupledAttentionLayer, SoftPairPooling
from .model import N_CATEGORY, N_SOURCE, N_TYPE

N_RECENCY_BUCKETS = 8  # 0, 1..3, 4..7, 8..15, 16..31, 32..63, 64..127, 128+


def _recency_bucket(positions: torch.Tensor) -> torch.Tensor:
    """Map 0-indexed newest-first history positions to 8 logarithmic recency buckets."""
    p = positions.clamp(min=0)
    bucket = torch.zeros_like(p, dtype=torch.long)
    for idx, threshold in enumerate((1, 4, 8, 16, 32, 64, 128), start=1):
        bucket = torch.where(p >= threshold, idx, bucket)
    return bucket


def _feed_dm_rk(values: torch.Tensor, valid: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute within-feed mean-deviation (_dm) and normalized rank (_rk) in FP32."""
    v = values.float()
    count = valid.sum(dim=1, keepdim=True).clamp_min(1).float()
    mean = torch.where(valid, v, 0.0).sum(dim=1, keepdim=True) / count
    dm = torch.where(valid, v - mean, float("nan"))

    left = v[:, :, None]
    right = v[:, None, :]
    valid_j = valid[:, None, :]
    less = (right < left).float() * valid_j
    equal = (right == left).float() * valid_j
    rank = (less.sum(dim=2) + 0.5 * equal.sum(dim=2) + 0.5) / count
    rk = torch.where(valid, rank, float("nan"))
    return dm, rk


class UserCandFusion(nn.Module):
    """Explicit multiplicative (c, u) interaction + FiLM modulation to prevent history=0 collapse."""

    def __init__(self, width: int, num_subspaces: int = 4, proj_dim: int = 32):
        super().__init__()
        self.proj_c = nn.Linear(128, num_subspaces * proj_dim, bias=False)
        self.proj_u = nn.Linear(128, num_subspaces * proj_dim, bias=False)
        in_dim = 128 + num_subspaces * proj_dim + 1
        self.pair_mlp = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, width),
            nn.GELU(),
            nn.Linear(width, width),
        )
        nn.init.zeros_(self.pair_mlp[-1].weight)
        nn.init.zeros_(self.pair_mlp[-1].bias)

        self.film = nn.Sequential(
            nn.Linear(128, width),
            nn.GELU(),
            nn.Linear(width, 2 * width),
        )
        nn.init.zeros_(self.film[-1].weight)
        nn.init.zeros_(self.film[-1].bias)

    def forward(self, c_tokens: torch.Tensor, c_emb: torch.Tensor,
                user: torch.Tensor, valid_pair: torch.Tensor) -> torch.Tensor:
        gate = valid_pair.to(c_tokens.dtype)[..., None]
        u_exp = user[:, None, :]
        raw_had = c_emb * u_exp
        proj_had = self.proj_c(c_emb) * self.proj_u(u_exp)
        pair_in = torch.cat([raw_had, proj_had, valid_pair.float()[..., None]], dim=-1)
        pair_in = pair_in * valid_pair.float()[..., None]
        delta = self.pair_mlp(pair_in).to(c_tokens.dtype) * gate

        gamma, beta = self.film(user).to(c_tokens.dtype).chunk(2, dim=-1)
        return c_tokens * (1.0 + gate * gamma[:, None, :]) + gate * beta[:, None, :] + delta


class DynamicIntentRouter(nn.Module):
    """Compresses variable-length history H into K multi-interest slots via cross-attention."""

    def __init__(self, width: int, heads: int, num_intents: int = 12, dropout: float = 0.1):
        super().__init__()
        if width % heads:
            raise ValueError("width must be divisible by heads")
        self.num_intents = num_intents
        self.heads = heads
        self.head_dim = width // heads
        self.slots = nn.Parameter(torch.randn(1, num_intents, width) * 0.05)
        self.q_norm_in = RMSNorm(width)
        self.kv_norm_in = RMSNorm(width)
        self.q_proj = nn.Linear(width, width)
        self.kv_proj = nn.Linear(width, 2 * width)
        self.q_norm = RMSNorm(self.head_dim)
        self.k_norm = RMSNorm(self.head_dim)
        self.out = nn.Linear(width, width)
        self.drop = nn.Dropout(dropout)
        self.norm2 = RMSNorm(width)
        self.ff = SwiGLU(width, dropout)

    def forward(self, h_enc: torch.Tensor, h_pad: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        b, h_len, width = h_enc.shape
        device = h_enc.device
        has_hist = (~h_pad).any(dim=1) if h_len > 0 else torch.zeros(b, dtype=torch.bool, device=device)
        intent_pad = (~has_hist)[:, None].expand(b, self.num_intents)
        if h_len == 0 or not has_hist.any():
            return h_enc.new_zeros((b, self.num_intents, width)), intent_pad

        x = self.slots.expand(b, -1, -1)
        q = self.q_proj(self.q_norm_in(x)).view(b, self.num_intents, self.heads, self.head_dim)
        k, v = self.kv_proj(self.kv_norm_in(h_enc)).chunk(2, dim=-1)
        k = k.view(b, h_len, self.heads, self.head_dim)
        v = v.view(b, h_len, self.heads, self.head_dim).transpose(1, 2)
        q = self.q_norm(q).transpose(1, 2)
        k = self.k_norm(k).transpose(1, 2)

        mask = h_pad[:, None, None, :].expand(b, 1, self.num_intents, h_len)
        all_masked = mask.all(dim=-1, keepdim=True)
        attn_mask = torch.zeros_like(mask, dtype=q.dtype).masked_fill(mask & ~all_masked, float("-inf"))
        msg = F.scaled_dot_product_attention(
            q, k, v, attn_mask=attn_mask,
            dropout_p=self.drop.p if self.training else 0.0,
        )
        msg = msg.transpose(1, 2).contiguous().view(b, self.num_intents, width)
        x = x + self.drop(self.out(msg))
        x = x + self.drop(self.ff(self.norm2(x)))
        x = x.masked_fill(intent_pad[..., None], 0.0)
        return x, intent_pad


class EventConditionedCrossLayer(nn.Module):
    """Cross-attention C -> [U | K_intents | H] with event_type, event_source & recency_bucket bias."""

    def __init__(self, width: int, heads: int, dropout: float = 0.1, hybrid_hstu: bool = False):
        super().__init__()
        if width % heads:
            raise ValueError("width must be divisible by heads")
        self.width = width
        self.heads = heads
        self.head_dim = width // heads
        self.hybrid_hstu = hybrid_hstu and (heads >= 2)
        self.n_soft = heads // 2 if self.hybrid_hstu else heads

        self.norm1 = RMSNorm(width)
        self.kv_norm = RMSNorm(width)
        self.q_proj = nn.Linear(width, width)
        self.kv_proj = nn.Linear(width, 2 * width)
        self.q_norm = RMSNorm(self.head_dim)
        self.k_norm = RMSNorm(self.head_dim)
        self.out = nn.Linear(width, width)
        self.drop = nn.Dropout(dropout)
        self.norm2 = RMSNorm(width)
        self.ff = SwiGLU(width, dropout)

        self.bias_cos = nn.Parameter(torch.zeros(heads))
        self.bias_cat = nn.Parameter(torch.zeros(heads))
        self.bias_recency = nn.Parameter(torch.zeros(N_RECENCY_BUCKETS, heads))
        self.bias_type = nn.Parameter(torch.zeros(N_TYPE, heads))
        self.bias_source = nn.Parameter(torch.zeros(N_SOURCE, heads))

    def forward(
        self,
        x: torch.Tensor,
        kv: torch.Tensor,
        cos: torch.Tensor,
        same: torch.Tensor,
        mask: torch.Tensor,
        h_offset: int,
        h_recency_bucket: torch.Tensor | None,
        h_type: torch.Tensor | None,
        h_source: torch.Tensor | None,
    ) -> torch.Tensor:
        b, q_len, width = x.shape
        k_len = kv.shape[1]
        q = self.q_proj(self.norm1(x)).view(b, q_len, self.heads, self.head_dim)
        k, v = self.kv_proj(self.kv_norm(kv)).chunk(2, dim=-1)
        k = k.view(b, k_len, self.heads, self.head_dim)
        v = v.view(b, k_len, self.heads, self.head_dim).transpose(1, 2)
        q = self.q_norm(q).transpose(1, 2)
        k = self.k_norm(k).transpose(1, 2)

        bias = (
            self.bias_cos[None, :, None, None] * cos[:, None]
            + self.bias_cat[None, :, None, None] * same[:, None]
        )
        if h_recency_bucket is not None and k_len > h_offset:
            ev_bias = (
                self.bias_recency[h_recency_bucket]
                + self.bias_type[h_type]
                + self.bias_source[h_source]
            ).permute(0, 2, 1)[:, :, None, :]
            bias = bias.clone()
            bias[:, :, :, h_offset:] = bias[:, :, :, h_offset:] + ev_bias

        bias = bias.to(q.dtype)
        all_masked = mask.all(dim=-1, keepdim=True)
        safe_mask = mask & ~all_masked

        if not self.hybrid_hstu:
            attn_mask = bias.masked_fill(safe_mask, float("-inf"))
            msg = F.scaled_dot_product_attention(
                q, k, v, attn_mask=attn_mask,
                dropout_p=self.drop.p if self.training else 0.0,
            )
        else:
            ns = self.n_soft
            attn_mask_s = bias[:, :ns].masked_fill(safe_mask, float("-inf"))
            msg_s = F.scaled_dot_product_attention(
                q[:, :ns], k[:, :ns], v[:, :ns], attn_mask=attn_mask_s,
                dropout_p=self.drop.p if self.training else 0.0,
            )
            scores_h = (q[:, ns:] @ k[:, ns:].transpose(-1, -2)) / math.sqrt(self.head_dim) + bias[:, ns:]
            safe_scores = scores_h.masked_fill(mask, 0.0)
            w_h = F.silu(safe_scores).masked_fill(mask, 0.0)
            valid_cnt = (~mask).sum(dim=-1, keepdim=True).clamp_min(1).to(w_h.dtype)
            w_h = self.drop(w_h / valid_cnt)
            msg_h = w_h @ v[:, ns:]
            msg = torch.cat([msg_s, msg_h], dim=1)

        msg = msg.transpose(1, 2).contiguous().view(b, q_len, width)
        x = x + self.drop(self.out(msg))
        x = x + self.drop(self.ff(self.norm2(x)))
        return x


class DualScaleSetLayer(nn.Module):
    """Candidate set block: half heads attend intra-category, half attend global feed + SetNorm."""

    def __init__(self, width: int, heads: int, dropout: float = 0.1, hybrid_hstu: bool = False):
        super().__init__()
        if width % heads or heads < 2:
            raise ValueError("DualScaleSetLayer requires width % heads == 0 and heads >= 2")
        self.width = width
        self.heads = heads
        self.head_dim = width // heads
        self.n_local = heads // 2
        self.hybrid_hstu = hybrid_hstu

        self.norm1 = RMSNorm(width)
        self.qkv = nn.Linear(width, 3 * width)
        self.q_norm = RMSNorm(self.head_dim)
        self.k_norm = RMSNorm(self.head_dim)
        self.out = nn.Linear(width, width)
        self.drop = nn.Dropout(dropout)
        self.set_center_scale = nn.Parameter(torch.zeros(width))
        self.norm2 = RMSNorm(width)
        self.ff = SwiGLU(width, dropout)
        self.bias_cos = nn.Parameter(torch.zeros(heads))
        self.bias_cat = nn.Parameter(torch.zeros(heads))

    def forward(
        self,
        x: torch.Tensor,
        cos_cc: torch.Tensor,
        same_cc: torch.Tensor,
        local_mask: torch.Tensor,
        global_mask: torch.Tensor,
        c_pad: torch.Tensor,
    ) -> torch.Tensor:
        b, n, width = x.shape
        q, k, v = self.qkv(self.norm1(x)).chunk(3, dim=-1)
        q = self.q_norm(q.view(b, n, self.heads, self.head_dim)).transpose(1, 2)
        k = self.k_norm(k.view(b, n, self.heads, self.head_dim)).transpose(1, 2)
        v = v.view(b, n, self.heads, self.head_dim).transpose(1, 2)

        bias = (
            self.bias_cos[None, :, None, None] * cos_cc[:, None]
            + self.bias_cat[None, :, None, None] * same_cc[:, None]
        ).to(q.dtype)

        nl = self.n_local
        attn_local = bias[:, :nl].masked_fill(local_mask, float("-inf"))
        msg_local = F.scaled_dot_product_attention(
            q[:, :nl], k[:, :nl], v[:, :nl], attn_mask=attn_local,
            dropout_p=self.drop.p if self.training else 0.0,
        )

        if not self.hybrid_hstu:
            attn_global = bias[:, nl:].masked_fill(global_mask, float("-inf"))
            msg_global = F.scaled_dot_product_attention(
                q[:, nl:], k[:, nl:], v[:, nl:], attn_mask=attn_global,
                dropout_p=self.drop.p if self.training else 0.0,
            )
        else:
            scores_g = (q[:, nl:] @ k[:, nl:].transpose(-1, -2)) / math.sqrt(self.head_dim) + bias[:, nl:]
            safe_scores = scores_g.masked_fill(global_mask, 0.0)
            w_g = F.silu(safe_scores).masked_fill(global_mask, 0.0)
            valid_cnt = (~global_mask).sum(dim=-1, keepdim=True).clamp_min(1).to(w_g.dtype)
            msg_global = self.drop(w_g / valid_cnt) @ v[:, nl:]

        msg = torch.cat([msg_local, msg_global], dim=1).transpose(1, 2).contiguous().view(b, n, width)
        x = x + self.drop(self.out(msg))

        # Explicit in-feed SetNorm residual (zero-init scale, masked on padding)
        valid = (~c_pad).to(x.dtype)[..., None]
        feed_mean = (x * valid).sum(dim=1, keepdim=True) / valid.sum(dim=1, keepdim=True).clamp_min(1.0)
        x = x + self.set_center_scale * (x - feed_mean) * valid

        x = x + self.drop(self.ff(self.norm2(x)))
        return x


class AgingAwareTabularEncoder(nn.Module):
    """Independent cf/it/gd1 dropout during training with exact on-the-fly _dm/_rk recomputation."""

    def __init__(
        self,
        tabular_columns: tuple[str, ...],
        width: int,
        cf_dropout: float = 0.35,
        it_dropout: float = 0.20,
        gd1_dropout: float = 0.25,
    ):
        super().__init__()
        self.columns = tuple(tabular_columns)
        self.cf_dropout = float(cf_dropout)
        self.it_dropout = float(it_dropout)
        self.gd1_dropout = float(gd1_dropout)

        name_to_idx = {name: i for i, name in enumerate(self.columns)}
        self.it_idx = [i for i, c in enumerate(self.columns) if c.startswith("it_")]
        self.cf_idx = [i for i, c in enumerate(self.columns) if c.startswith("cf_")]
        self.gd1_idx = [i for i, c in enumerate(self.columns) if c.startswith("gd1_")]

        # Group derived (_dm, _rk) columns by their base column to compute each O(N^2) rank once.
        derived_by_src: dict[int, list[tuple[int, str]]] = {}
        for i, col in enumerate(self.columns):
            if col.endswith("_dm") and col[:-3] in name_to_idx:
                derived_by_src.setdefault(name_to_idx[col[:-3]], []).append((i, "dm"))
            elif col.endswith("_rk") and col[:-3] in name_to_idx:
                derived_by_src.setdefault(name_to_idx[col[:-3]], []).append((i, "rk"))
        self.derived_by_src = list(derived_by_src.items())

        t = len(self.columns)
        self.input = nn.Sequential(nn.Linear(2 * t, width), nn.LayerNorm(width), nn.GELU())
        self.output = nn.Linear(width, width)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def prepare_inputs(self, values: torch.Tensor, c_pad: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Apply block-wise aging dropout in train(), recompute _dm/_rk, and return (encoded, cov)."""
        with torch.autocast(device_type=values.device.type, enabled=False):
            v = values.float().clone()
            if self.training:
                b, n, _ = v.shape
                for idxs, prob in (
                    (self.cf_idx, self.cf_dropout),
                    (self.it_idx, self.it_dropout),
                    (self.gd1_idx, self.gd1_dropout),
                ):
                    if idxs and prob > 0.0:
                        drop = torch.rand((b, n), device=v.device) < prob
                        v[:, :, idxs] = v[:, :, idxs].masked_fill(drop[..., None], float("nan"))

                valid_c = ~c_pad
                for src, targets in self.derived_by_src:
                    base = v[:, :, src]
                    dm, rk = _feed_dm_rk(base, valid_c & torch.isfinite(base))
                    for dst, kind in targets:
                        v[:, :, dst] = dm if kind == "dm" else rk

            missing = ~torch.isfinite(v)
            clean = torch.where(missing, torch.zeros_like(v), v)
            clean = clean.sign() * torch.log1p(clean.abs())

            def _has(idxs: list[int]) -> torch.Tensor:
                if not idxs:
                    return torch.zeros(v.shape[:2], device=v.device, dtype=torch.float32)
                return (~missing[:, :, idxs]).any(dim=-1).float()

            cov = torch.stack([_has(self.it_idx), _has(self.cf_idx), _has(self.gd1_idx)], dim=-1)
            encoded = torch.cat([clean, missing.float()], dim=-1)
        return encoded, cov

    def forward(self, values: torch.Tensor, c_pad: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        encoded, cov = self.prepare_inputs(values, c_pad)
        return self.output(self.input(encoded.to(self.input[0].weight.dtype))), cov


class SoloTransformerRanker(nn.Module):
    def __init__(
        self,
        width: int = 256,
        heads: int = 8,
        dropout: float = 0.1,
        enc_layers: int = 2,
        cross_layers: int = 2,
        set_layers: int = 3,
        num_intents: int = 12,
        pair_metrics: int = 4,
        pair_proj_dim: int = 48,
        pair_gates: int = 4,
        hybrid_hstu: bool = False,
        candidate_attention: bool = True,
        use_numeric_ple: bool = True,
        numeric_bins=None,
        tabular_columns: tuple[str, ...] | list[str] | None = None,
        cf_dropout: float = 0.35,
        it_dropout: float = 0.20,
        gd1_dropout: float = 0.25,
        empty_hist_prob: float = 0.04,
        hist_event_dropout: float = 0.10,
    ):
        super().__init__()
        if min(enc_layers, cross_layers, set_layers, num_intents) < 0:
            raise ValueError("enc_layers, cross_layers, set_layers and num_intents must be nonnegative")
        self.width = width
        self.candidate_attention = candidate_attention
        self.empty_hist_prob = float(empty_hist_prob)
        self.hist_event_dropout = float(hist_event_dropout)
        self.use_numeric_ple = use_numeric_ple

        self.item = nn.Linear(128, width, bias=False)
        self.user = nn.Linear(128, width, bias=False)
        self.category = nn.Embedding(N_CATEGORY, width)
        self.event_type = nn.Embedding(N_TYPE, width)
        self.event_source = nn.Embedding(N_SOURCE, width)
        self.recency = nn.Embedding(MAX_HISTORY, width)
        self.type_emb = nn.Embedding(3, width)
        self.feed_length = nn.Embedding(301, width)
        self.history_length = nn.Embedding(MAX_HISTORY + 1, width)
        self.missing = nn.Embedding(2, width)
        self.floats = nn.Linear(len(FLOATS), width)

        self.numeric = (
            PiecewiseLinearEncoder(N_NUMERIC_FEATURES, width, bins=numeric_bins)
            if use_numeric_ple else None
        )
        self.user_cand_fusion = UserCandFusion(width)

        self.encoder = nn.ModuleList(
            DecoupledAttentionLayer(width, heads, dropout, is_cross=False) for _ in range(enc_layers)
        )
        self.intent_router = DynamicIntentRouter(width, heads, num_intents, dropout) if num_intents > 0 else None
        self.pair_pool = SoftPairPooling(width, pair_metrics, pair_proj_dim, pair_gates)
        self.cross_layers = nn.ModuleList(
            EventConditionedCrossLayer(width, heads, dropout, hybrid_hstu=hybrid_hstu)
            for _ in range(cross_layers)
        )
        self.set_layers = nn.ModuleList(
            DualScaleSetLayer(width, heads, dropout, hybrid_hstu=hybrid_hstu)
            for _ in range(set_layers)
        )
        self.norm = RMSNorm(width)
        score_in = width + (N_SKIP_SCALARS if use_numeric_ple else 0)
        self.content_head = nn.Sequential(nn.Linear(score_in, width), nn.GELU(), nn.Linear(width, 1))

        # Stream 2: Disentangled collaborative delta stream + coverage-aware gate
        cols = tuple(tabular_columns or ())
        if cols:
            self.tabular = AgingAwareTabularEncoder(cols, width, cf_dropout, it_dropout, gd1_dropout)
            self.collab_set = DualScaleSetLayer(width, max(2, heads // 2), dropout, hybrid_hstu=False)
            self.collab_norm = RMSNorm(width)
            self.collab_head = nn.Sequential(nn.Linear(width, width // 2), nn.GELU(), nn.Linear(width // 2, 1))
            nn.init.zeros_(self.collab_head[-1].weight)
            nn.init.zeros_(self.collab_head[-1].bias)
            # Gate inputs: [has_it, has_cf, has_gd1, is_empty_hist, log_c_len, log_h_len]
            self.coverage_gate = nn.Sequential(nn.Linear(6, 32), nn.GELU(), nn.Linear(32, 1))
        else:
            self.tabular = None
            self.collab_set = None
            self.collab_norm = None
            self.collab_head = None
            self.coverage_gate = None

        init_token_scales(
            self.item, self.user,
            (self.category, self.event_type, self.event_source, self.recency,
             self.type_emb, self.feed_length, self.history_length, self.missing),
        )

    @staticmethod
    def _one_hot(category: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        valid_cat = valid & (category >= 0) & (category < N_CATEGORIES)
        hot = F.one_hot(category.clamp(0, N_CATEGORIES - 1).long(), N_CATEGORIES).float()
        return hot * valid_cat[..., None].float()

    def _augment_history_pad(self, h_pad: torch.Tensor) -> torch.Tensor:
        if not self.training or h_pad.shape[1] == 0:
            return h_pad
        aug = h_pad.clone()
        b, h_len = aug.shape
        if self.hist_event_dropout > 0.0:
            ev_drop = torch.rand((b, h_len), device=aug.device) < self.hist_event_dropout
            aug = aug | ev_drop
        if self.empty_hist_prob > 0.0:
            empty = torch.rand((b, 1), device=aug.device) < self.empty_hist_prob
            aug = aug | empty
        return aug

    def forward(self, batch: dict, *, return_aux: bool = False, modality_dropout: float = 0.0):
        c_pad = batch["c_pad"]
        h_pad = self._augment_history_pad(batch["h_pad"])
        b, c_len = c_pad.shape
        h_len = h_pad.shape[1]
        device = c_pad.device

        aug_batch = batch if h_pad is batch["h_pad"] else {**batch, "h_pad": h_pad}
        c_emb, h_emb, user = normalize_feed_vectors(aug_batch)
        floats = torch.nan_to_num(batch["floats"].float(), nan=0.0, posinf=0.0, neginf=0.0)

        c_valid = ~c_pad
        h_valid = ~h_pad
        c_count = c_valid.sum(1).clamp(max=300)
        h_count = h_valid.sum(1).clamp(max=MAX_HISTORY)

        # Optional H-063 modality dropout (strictly only when h_count > 0)
        if self.training and modality_dropout > 0.0:
            drop_mod = (torch.rand(b, device=device) < modality_dropout) & (h_count > 0)
            if drop_mod.any():
                # Zero the normalized user vector itself: the local `user` is what every
                # downstream branch reads (u_token, m_emb, fusion, cos_cu, numeric features).
                user = user.masked_fill(drop_mod[:, None], 0.0)
                floats = floats.masked_fill(drop_mod[:, None, None], 0.0)
                aug_batch = {**aug_batch, "floats": floats, "user": user}

        # --- Stage 1: HistoryEncoder([U | H]) + DynamicIntentRouter ---
        positions = (h_valid.cumsum(1) - 1).clamp(0, MAX_HISTORY - 1)
        h_type_ids = batch["h_type"].long().clamp(0, N_TYPE - 1)
        h_src_ids = batch["h_source"].long().clamp(0, N_SOURCE - 1)
        h_rec_bkt = _recency_bucket(positions)

        u_token = self.user(user)[:, None] + self.history_length(h_count)[:, None] + self.type_emb.weight[0]
        h_tokens = (
            self.item(h_emb)
            + self.category((batch["h_category"] + 128).clamp(0, N_CATEGORY - 1))
            + self.event_type(h_type_ids)
            + self.event_source(h_src_ids)
            + self.recency(positions)
            + self.missing(batch["h_missing"].long().clamp(0, 1))
            + self.type_emb.weight[1]
        )
        memory = torch.cat([u_token, h_tokens], dim=1)
        m_pad = torch.cat([torch.zeros((b, 1), dtype=torch.bool, device=device), h_pad], dim=1)

        h_hot = self._one_hot(batch["h_category"], h_valid)
        c_hot = self._one_hot(batch["category"], c_valid)
        with torch.autocast(device_type=device.type, enabled=False):
            m_emb = torch.cat([user[:, None], h_emb], dim=1)
            m_hot = torch.cat([torch.zeros((b, 1, N_CATEGORIES), device=device), h_hot], dim=1)
            cos_mm = m_emb @ m_emb.transpose(-1, -2)
            same_mm = m_hot @ m_hot.transpose(-1, -2)

        enc_mask = m_pad[:, None, None, :].expand(-1, 1, 1 + h_len, -1).clone()
        enc_mask = enc_mask.masked_fill(m_pad[:, None, :, None], True)
        enc_mask[:, :, :, 0] = torch.where(m_pad[:, None, :], False, enc_mask[:, :, :, 0])
        for layer in self.encoder:
            memory = layer(memory, cos_mm, same_mm, enc_mask)

        u_enc, h_enc = memory[:, :1], memory[:, 1:]
        if self.intent_router is not None:
            intents, intent_pad = self.intent_router(h_enc, h_pad)
            cross_kv = torch.cat([u_enc, intents, h_enc], dim=1)
            cross_pad = torch.cat(
                [torch.zeros((b, 1), dtype=torch.bool, device=device), intent_pad, h_pad], dim=1
            )
            k_slots = intents.shape[1]
        else:
            cross_kv, cross_pad, k_slots = memory, m_pad, 0
        h_offset = 1 + k_slots

        # --- Stage 2: Candidate Content Tokens + (C, U) Fusion + PLE-16 + SoftPairPooling ---
        cat_emb_c = self.category((batch["category"] + 128).clamp(0, N_CATEGORY - 1))
        feed_emb_c = self.feed_length(c_count)[:, None]
        c_tokens = (
            self.item(c_emb)
            + cat_emb_c
            + self.missing(batch["c_missing"].long().clamp(0, 1))
            + self.floats(floats)
            + feed_emb_c
            + self.type_emb.weight[2]
        )
        valid_c_emb = c_valid & ~batch["c_missing"].bool()
        valid_h_emb = h_valid & ~batch["h_missing"].bool()
        valid_cu = valid_c_emb & user.ne(0).any(dim=-1)[:, None]
        c_tokens = self.user_cand_fusion(c_tokens, c_emb, user, valid_cu)

        skip_scalars = None
        if self.numeric is not None:
            numeric, skip_scalars = compute_feed_numeric_features(aug_batch, c_emb, user, h_emb)
            c_tokens = c_tokens + self.numeric(numeric)

        c_tokens = c_tokens + self.pair_pool(c_emb, h_emb, h_enc, c_hot, h_hot, valid_c_emb, valid_h_emb)

        # --- Stage 3: Event-Conditioned Cross-Attn C -> [U | K_intents | H] ---
        with torch.autocast(device_type=device.type, enabled=False):
            cos_cu = (c_emb * user[:, None, :]).sum(dim=-1, keepdim=True)
            cos_ch = c_emb @ h_emb.transpose(-1, -2) if h_len > 0 else c_emb.new_zeros((b, c_len, 0))
            cos_ck = c_emb.new_zeros((b, c_len, k_slots))
            cos_cm = torch.cat([cos_cu, cos_ck, cos_ch], dim=-1)

            same_ch = c_hot @ h_hot.transpose(-1, -2) if h_len > 0 else c_emb.new_zeros((b, c_len, 0))
            same_cm = torch.cat([c_emb.new_zeros((b, c_len, h_offset)), same_ch], dim=-1)

        cross_mask = cross_pad[:, None, None, :].expand(-1, 1, c_len, -1)
        for layer in self.cross_layers:
            c_tokens = layer(
                c_tokens, cross_kv, cos_cm, same_cm, cross_mask,
                h_offset=h_offset,
                h_recency_bucket=h_rec_bkt if h_len > 0 else None,
                h_type=h_type_ids if h_len > 0 else None,
                h_source=h_src_ids if h_len > 0 else None,
            )

        # --- Stage 4: Dual-Scale Candidate Set-Attention (Local Intra-Cat + Global Feed) ---
        with torch.autocast(device_type=device.type, enabled=False):
            cos_cc = c_emb @ c_emb.transpose(-1, -2)
            same_cc = c_hot @ c_hot.transpose(-1, -2)

        eye_c = torch.eye(c_len, dtype=torch.bool, device=device)
        if self.candidate_attention:
            global_mask = c_pad[:, None, None, :].expand(-1, 1, c_len, -1).clone()
            global_mask = global_mask.masked_fill(c_pad[:, None, :, None], True)
            global_mask = torch.where(eye_c[None, None, :, :], False, global_mask)
            local_mask = global_mask | (same_cc[:, None] < 0.5)
            local_mask = torch.where(eye_c[None, None, :, :], False, local_mask)
        else:
            global_mask = (~eye_c)[None, None, :, :].expand(b, 1, -1, -1)
            local_mask = global_mask

        for layer in self.set_layers:
            c_tokens = layer(c_tokens, cos_cc, same_cc, local_mask, global_mask, c_pad)

        c_out = self.norm(c_tokens)
        c_out_head = torch.cat([c_out, skip_scalars.to(c_out.dtype)], dim=-1) if skip_scalars is not None else c_out
        s_content = self.content_head(c_out_head).squeeze(-1)

        # --- Stage 5: Disentangled Collaborative Stream + Coverage Gate ---
        if self.tabular is None:
            return (s_content, s_content) if return_aux else s_content

        tab_emb, cov = self.tabular(batch["tabular"].float(), c_pad)
        # Detached content/context anchors prevent collab stream from pulling backbone weights
        collab_tokens = tab_emb + 0.1 * c_out.detach() + cat_emb_c.detach() + feed_emb_c.detach()
        collab_tokens = self.collab_set(collab_tokens, cos_cc, same_cc, local_mask, global_mask, c_pad)
        delta_collab = self.collab_head(self.collab_norm(collab_tokens)).squeeze(-1)

        is_empty_h = (h_count == 0).float()[:, None].expand(b, c_len)
        log_c = (torch.log1p(c_count.float()) / math.log(301.0))[:, None].expand(b, c_len)
        log_h = (torch.log1p(h_count.float()) / math.log(MAX_HISTORY + 1.0))[:, None].expand(b, c_len)
        gate_in = torch.cat([cov, is_empty_h[..., None], log_c[..., None], log_h[..., None]], dim=-1)
        gate = torch.sigmoid(self.coverage_gate(gate_in.to(self.coverage_gate[0].weight.dtype))).squeeze(-1)

        logits = s_content + gate * delta_collab
        return (logits, s_content) if return_aux else logits
