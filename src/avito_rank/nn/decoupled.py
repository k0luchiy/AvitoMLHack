"""Orthogonal decoupled 3-stage transformer ranker for ensembling with FeedGraphRanker.

Architecture:
1. HistoryEncoder([U | H]) encodes user and history independently of candidates.
2. SoftPairPooling + Cross-Attn(C -> [U | H]) matches candidates to history without C-C competition.
3. Set-Attn(C <-> C) models candidate set interactions (no CATEGORY hub nodes).

Uses the same inductive inputs, FP32 PLE-16 numeric context, and TabularEncoder.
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
)
from .data import FLOATS, MAX_HISTORY
from .model import N_CATEGORY, N_SOURCE, N_TYPE

_THRESHOLDS = (0.6, 0.8, 0.9)


class SoftPairPooling(nn.Module):
    """Unnormalized soft-max and soft-threshold counts over candidate x history pairs in FP32."""

    def __init__(self, width: int, pair_metrics: int = 4, pair_proj_dim: int = 48, pair_gates: int = 4):
        super().__init__()
        if pair_metrics < 1 or pair_proj_dim < 1 or pair_gates < 1:
            raise ValueError("pair_metrics, pair_proj_dim and pair_gates must be positive")
        self.pair_metrics = pair_metrics
        self.pair_gates = pair_gates
        self.projections = nn.ModuleList(
            nn.Linear(128, pair_proj_dim, bias=False) for _ in range(pair_metrics - 1)
        )
        self.gate_proj = nn.Linear(width, pair_gates)
        self.log_tau = nn.Parameter(torch.full((pair_metrics, pair_gates), math.log(0.05)))
        self.thresholds = nn.Parameter(torch.tensor(_THRESHOLDS, dtype=torch.float32))
        out_dim = pair_metrics * pair_gates * (2 + len(_THRESHOLDS))
        self.mlp = nn.Sequential(
            nn.LayerNorm(out_dim),
            nn.Linear(out_dim, width),
            nn.GELU(),
            nn.Linear(width, width),
        )

    @staticmethod
    def _soft_max(logits: torch.Tensor, valid: torch.Tensor, tau: torch.Tensor) -> torch.Tensor:
        has_pair = valid.any(dim=-1, keepdim=True)  # [B, C, 1]
        masked = logits.masked_fill(~valid[:, None, None, :, :], -1e9)
        lse = torch.logsumexp(masked, dim=-1)  # [B, K, M, C]
        out = tau[None, :, :, None] * lse
        return torch.where(has_pair[:, None, None, :, 0], out, 0.0)

    def forward(
        self,
        cand: torch.Tensor,
        hist: torch.Tensor,
        h_enc: torch.Tensor,
        c_hot: torch.Tensor,
        h_hot: torch.Tensor,
        valid_c_emb: torch.Tensor,
        valid_h_emb: torch.Tensor,
    ) -> torch.Tensor:
        b, c_len, _ = cand.shape
        h_len = hist.shape[1]
        out_dim = self.pair_metrics * self.pair_gates * (2 + len(_THRESHOLDS))
        if h_len == 0:
            return self.mlp(cand.new_zeros((b, c_len, out_dim)))

        with torch.autocast(device_type=cand.device.type, enabled=False):
            cand_f = cand.float()
            hist_f = hist.float()
            metrics = [torch.einsum("bnd,bhd->bnh", cand_f, hist_f)]
            for proj in self.projections:
                cp = F.normalize(proj(cand_f), dim=-1)
                hp = F.normalize(proj(hist_f), dim=-1)
                metrics.append(torch.einsum("bnd,bhd->bnh", cp, hp))
            sims = torch.stack(metrics, dim=1)  # [B, K, C, H]

            gate_logits = self.gate_proj(h_enc.float())  # [B, H, M]
            log_g = F.logsigmoid(gate_logits).permute(0, 2, 1)  # [B, M, H]
            g = torch.sigmoid(gate_logits).permute(0, 2, 1)  # [B, M, H]

            valid_pair = valid_c_emb[:, :, None] & valid_h_emb[:, None, :]  # [B, C, H]
            same_cat = (c_hot @ h_hot.transpose(-1, -2)) > 0.5
            valid_sc = valid_pair & same_cat

            tau = self.log_tau.float().exp().clamp_min(1e-3)
            scaled = sims[:, :, None] / tau[None, :, :, None, None] + log_g[:, None, :, None, :]
            soft_max_all = self._soft_max(scaled, valid_pair, tau).permute(0, 3, 1, 2).reshape(b, c_len, -1)
            soft_max_sc = self._soft_max(scaled, valid_sc, tau).permute(0, 3, 1, 2).reshape(b, c_len, -1)

            thresh = self.thresholds.float()[None, None, :, None, None]
            probs = torch.sigmoid((sims[:, :, None] - thresh) / 0.03) * valid_pair[:, None, None]
            soft_cnt = torch.log1p(torch.einsum("bktch,bmh->bkmtc", probs, g).clamp_min(0.0))
            soft_cnt = soft_cnt.permute(0, 4, 1, 2, 3).reshape(b, c_len, -1)

            pooled = torch.cat([soft_max_all, soft_max_sc, soft_cnt], dim=-1)
        return self.mlp(pooled.to(self.mlp[0].weight.dtype))


class DecoupledAttentionLayer(nn.Module):
    """Pre-RMSNorm attention block with QK-Norm, SDPA, SwiGLU, and pairwise edge biases."""

    def __init__(self, width: int, heads: int, dropout: float = 0.1, *,
                 is_cross: bool = False, has_recency: bool = False):
        super().__init__()
        if width % heads:
            raise ValueError("width must be divisible by heads")
        self.width, self.heads = width, heads
        self.head_dim = width // heads
        self.is_cross = is_cross
        self.has_recency = has_recency

        self.norm1 = RMSNorm(width)
        self.norm2 = RMSNorm(width)
        self.q_norm = RMSNorm(self.head_dim)
        self.k_norm = RMSNorm(self.head_dim)
        if is_cross:
            self.q_proj = nn.Linear(width, width)
            self.kv_proj = nn.Linear(width, 2 * width)
            self.kv_norm = RMSNorm(width)
        else:
            self.qkv = nn.Linear(width, 3 * width)
        self.out = nn.Linear(width, width)
        self.dropout = nn.Dropout(dropout)
        self.ff = SwiGLU(width, dropout)
        self.bias_cos = nn.Parameter(torch.zeros(heads))
        self.bias_cat = nn.Parameter(torch.zeros(heads))
        self.bias_recency = nn.Parameter(torch.zeros(heads)) if has_recency else None

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        same: torch.Tensor,
        mask: torch.Tensor,
        kv: torch.Tensor | None = None,
        recency: torch.Tensor | None = None,
    ) -> torch.Tensor:
        b, q_len, width = x.shape
        h = self.norm1(x)
        if self.is_cross:
            k_len = kv.shape[1]
            q = self.q_proj(h).view(b, q_len, self.heads, self.head_dim)
            k, v = self.kv_proj(self.kv_norm(kv)).chunk(2, dim=-1)
            k = k.view(b, k_len, self.heads, self.head_dim)
            v = v.view(b, k_len, self.heads, self.head_dim).transpose(1, 2)
        else:
            q, k, v = self.qkv(h).chunk(3, dim=-1)
            q = q.view(b, q_len, self.heads, self.head_dim)
            k = k.view(b, q_len, self.heads, self.head_dim)
            v = v.view(b, q_len, self.heads, self.head_dim).transpose(1, 2)

        q = self.q_norm(q).transpose(1, 2)
        k = self.k_norm(k).transpose(1, 2)

        bias = (
            self.bias_cos[None, :, None, None] * cos[:, None]
            + self.bias_cat[None, :, None, None] * same[:, None]
        )
        if self.bias_recency is not None and recency is not None:
            bias = bias + self.bias_recency[None, :, None, None] * recency[:, None]

        all_masked = mask.all(dim=-1, keepdim=True)
        attn_mask = bias.to(q.dtype).masked_fill(mask & ~all_masked, float("-inf"))
        message = F.scaled_dot_product_attention(
            q, k, v, attn_mask=attn_mask,
            dropout_p=self.dropout.p if self.training else 0.0,
        )
        message = message.transpose(1, 2).contiguous().view(b, q_len, width)
        x = x + self.dropout(self.out(message))
        x = x + self.dropout(self.ff(self.norm2(x)))
        return x


class DecoupledTransformerRanker(nn.Module):
    """3-stage decoupled ranker: HistoryEncoder([U|H]) -> Cross-Attn + SoftPairPooling -> Set-Attn(C<->C)."""

    def __init__(
        self,
        width: int = 192,
        heads: int = 6,
        dropout: float = 0.1,
        candidate_attention: bool = True,
        enc_layers: int = 2,
        cross_layers: int = 2,
        set_layers: int = 2,
        pair_metrics: int = 4,
        pair_proj_dim: int = 48,
        pair_gates: int = 4,
        tabular_features: int = 0,
        tabular_norm: str = "log1p",
        collab_row_dropout: float = 0.0,
        use_numeric_ple: bool = True,
        numeric_bins=None,
    ):
        super().__init__()
        if tabular_norm not in ("none", "log1p"):
            raise ValueError("tabular_norm must be 'none' or 'log1p'")
        if not 0.0 <= float(collab_row_dropout) <= 1.0:
            raise ValueError(f"collab_row_dropout must be in [0, 1], got {collab_row_dropout}")
        if min(enc_layers, cross_layers, set_layers) < 0:
            raise ValueError("enc_layers, cross_layers and set_layers must be nonnegative")
        self.width = width
        self.candidate_attention = candidate_attention
        self.tabular_norm = tabular_norm
        self.use_numeric_ple = use_numeric_ple

        self.item = nn.Linear(128, width, bias=False)
        self.user = nn.Linear(128, width, bias=False)
        self.category = nn.Embedding(N_CATEGORY, width)
        self.event_type = nn.Embedding(N_TYPE, width)
        self.event_source = nn.Embedding(N_SOURCE, width)
        self.recency = nn.Embedding(MAX_HISTORY, width)
        self.type_emb = nn.Embedding(3, width)  # 0: user, 1: history, 2: candidate
        self.feed_length = nn.Embedding(301, width)
        self.history_length = nn.Embedding(MAX_HISTORY + 1, width)
        self.missing = nn.Embedding(2, width)
        self.floats = nn.Linear(len(FLOATS), width)

        self.numeric = PiecewiseLinearEncoder(N_NUMERIC_FEATURES, width, bins=numeric_bins) if use_numeric_ple else None
        if tabular_features:
            self.tabular = (
                nn.Linear(tabular_features, width) if tabular_norm == "none"
                else TabularEncoder(tabular_features, width, row_dropout=collab_row_dropout)
            )
        else:
            self.tabular = None

        self.encoder = nn.ModuleList(
            DecoupledAttentionLayer(width, heads, dropout, is_cross=False) for _ in range(enc_layers)
        )
        self.pair_pool = SoftPairPooling(width, pair_metrics, pair_proj_dim, pair_gates)
        self.cross_layers = nn.ModuleList(
            DecoupledAttentionLayer(width, heads, dropout, is_cross=True, has_recency=True)
            for _ in range(cross_layers)
        )
        self.set_layers = nn.ModuleList(
            DecoupledAttentionLayer(width, heads, dropout, is_cross=False) for _ in range(set_layers)
        )
        self.norm = RMSNorm(width)
        score_in = width + (N_SKIP_SCALARS if use_numeric_ple else 0)
        self.score = nn.Sequential(nn.Linear(score_in, width), nn.GELU(), nn.Linear(width, 1))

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

    def forward(self, batch: dict) -> torch.Tensor:
        c_pad, h_pad = batch["c_pad"], batch["h_pad"]
        b, c_len = c_pad.shape
        h_len = h_pad.shape[1]
        device = c_pad.device

        c_emb, h_emb, user = normalize_feed_vectors(batch)
        c_count = (~c_pad).sum(1).clamp(max=300)
        h_count = (~h_pad).sum(1).clamp(max=MAX_HISTORY)
        c_valid = ~c_pad
        h_valid = ~h_pad

        # --- Stage 1: HistoryEncoder([U | H]) ---
        positions = ((~h_pad).cumsum(1) - 1).clamp(0, MAX_HISTORY - 1)
        u_token = self.user(user)[:, None] + self.history_length(h_count)[:, None] + self.type_emb.weight[0]
        h_tokens = (
            self.item(h_emb)
            + self.category((batch["h_category"] + 128).clamp(0, N_CATEGORY - 1))
            + self.event_type(batch["h_type"].clamp(0, N_TYPE - 1))
            + self.event_source(batch["h_source"].clamp(0, N_SOURCE - 1))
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

        # --- Stage 2: Candidate tokens + PLE-16 + Tabular + SoftPairPooling + Cross-Attn ---
        c_tokens = (
            self.item(c_emb)
            + self.category((batch["category"] + 128).clamp(0, N_CATEGORY - 1))
            + self.missing(batch["c_missing"].long().clamp(0, 1))
            + self.floats(torch.nan_to_num(batch["floats"].float(), nan=0.0, posinf=0.0, neginf=0.0))
            + self.feed_length(c_count)[:, None]
            + self.type_emb.weight[2]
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
                c_tokens = c_tokens + self.tabular(torch.nan_to_num(tabular, nan=0.0, posinf=0.0, neginf=0.0))

        valid_c_emb = c_valid & ~batch["c_missing"].bool()
        valid_h_emb = h_valid & ~batch["h_missing"].bool()
        c_tokens = c_tokens + self.pair_pool(
            c_emb, h_emb, memory[:, 1:], c_hot, h_hot, valid_c_emb, valid_h_emb,
        )

        with torch.autocast(device_type=device.type, enabled=False):
            cos_cm = c_emb @ m_emb.transpose(-1, -2)
            same_cm = c_hot @ m_hot.transpose(-1, -2)
            if h_len > 0:
                rec_h = (torch.log1p(positions.float()) / math.log(MAX_HISTORY + 1)).masked_fill(h_pad, 0.0)
                rec_cm = torch.cat([
                    torch.zeros((b, c_len, 1), device=device),
                    rec_h[:, None, :].expand(-1, c_len, -1),
                ], dim=-1)
            else:
                rec_cm = torch.zeros((b, c_len, 1), device=device)

        cross_mask = m_pad[:, None, None, :].expand(-1, 1, c_len, -1)
        for layer in self.cross_layers:
            c_tokens = layer(c_tokens, cos_cm, same_cm, cross_mask, kv=memory, recency=rec_cm)

        # --- Stage 3: Set-Attn(C <-> C) ---
        with torch.autocast(device_type=device.type, enabled=False):
            cos_cc = c_emb @ c_emb.transpose(-1, -2)
            same_cc = c_hot @ c_hot.transpose(-1, -2)
        eye_c = torch.eye(c_len, dtype=torch.bool, device=device)
        if self.candidate_attention:
            set_mask = c_pad[:, None, None, :].expand(-1, 1, c_len, -1).clone()
            set_mask = set_mask.masked_fill(c_pad[:, None, :, None], True)
            set_mask = torch.where(eye_c[None, None, :, :], False, set_mask)
        else:
            set_mask = (~eye_c)[None, None, :, :].expand(b, 1, -1, -1)
        for layer in self.set_layers:
            c_tokens = layer(c_tokens, cos_cc, same_cc, set_mask)

        c_out = self.norm(c_tokens)
        if skip_scalars is not None:
            c_out = torch.cat([c_out, skip_scalars.to(c_out.dtype)], dim=-1)
        return self.score(c_out).squeeze(-1)
