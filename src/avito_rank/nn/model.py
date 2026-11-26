"""History-aware candidate-set transformer (H-006).

Tokens:
  * candidates: f1..f5, category embedding, item embedding (unit-normalised int8 vector), missing flag and
    explicit similarities -- cos(user, item), max / mean / newest-16 max cos to the history;
  * memory: the user token (always present, so an empty history never leaves attention without keys)
    plus history events: item embedding, category, event type, event source, recency index.
Each layer: self-attention over the feed's candidates, cross-attention to the memory, feed-forward.
One logit per candidate; the feed is ranked by it.
"""
import torch
from torch import nn
from torch.nn import functional as F

from .data import FLOATS, MAX_HISTORY

N_CATEGORY = 256   # category_id is int8: +128 shifts it into [0, 256)
N_TYPE = 32
N_SOURCE = 32
RECENT = 16
N_SIM = 4


class NNRanker(nn.Module):
    def __init__(self, width: int = 128, layers: int = 2, heads: int = 4, dropout: float = 0.1,
                 candidate_attention: bool = True, multitask: bool = False, modality_dropout: float = 0.0):
        super().__init__()
        if not 0.0 <= modality_dropout <= 1.0:
            raise ValueError(f"modality_dropout must be in [0, 1], got {modality_dropout}")
        self.candidate_attention = candidate_attention
        self.multitask = multitask
        self.modality_dropout = float(modality_dropout)
        cat_dim = 16
        self.category = nn.Embedding(N_CATEGORY, cat_dim)
        self.candidate = nn.Sequential(
            nn.Linear(len(FLOATS) + cat_dim + 128 + 1 + N_SIM, width), nn.GELU(), nn.Linear(width, width))
        self.user = nn.Linear(128, width)
        self.history = nn.Linear(128 + 1 + cat_dim, width)
        self.event_type = nn.Embedding(N_TYPE, width)
        self.event_source = nn.Embedding(N_SOURCE, width)
        self.recency = nn.Embedding(MAX_HISTORY, width)
        self.layers = nn.ModuleList(
            nn.TransformerDecoderLayer(width, heads, dim_feedforward=2 * width, dropout=dropout,
                                       batch_first=True, norm_first=True)
            for _ in range(layers))
        self.norm = nn.LayerNorm(width)
        self.score = nn.Sequential(nn.Linear(width + N_SIM, width), nn.GELU(), nn.Linear(width, 1))
        # Multi-task probability head: P(y=1) per candidate, trained with BCE alongside the ranking loss.
        self.probability = nn.Sequential(nn.Linear(width + N_SIM, width), nn.GELU(), nn.Linear(width, 1))

    @staticmethod
    def similarities(cand: torch.Tensor, user: torch.Tensor, hist: torch.Tensor, h_pad: torch.Tensor,
                     h_missing: torch.Tensor) -> torch.Tensor:
        """[B, N, 4]: cos(user, cand), max / mean cos to history events with vectors, max over the newest 16."""
        to_user = (cand * user[:, None, :]).sum(-1)
        sim = torch.einsum("bnd,bhd->bnh", cand, hist)
        valid = (~h_pad) & (h_missing == 0)
        none = ~valid.any(1)  # [B]
        masked = sim.masked_fill(~valid[:, None, :], -2.0)
        best = masked.max(-1).values
        mean = (sim * valid[:, None, :]).sum(-1) / valid.sum(1).clamp(min=1)[:, None]
        recent = masked[:, :, :RECENT].max(-1).values if masked.shape[-1] else best
        best = best.masked_fill(none[:, None], 0.0)
        recent = recent.masked_fill(none[:, None] | (recent < -1.5), 0.0)
        return torch.stack([to_user, best, mean, recent], dim=-1)

    def forward(self, batch: dict, return_prob: bool = False, modality_dropout: float | None = None):
        cand = F.normalize(batch["c_emb"].float(), dim=-1)
        user = F.normalize(batch["user"].float(), dim=-1)
        hist = F.normalize(batch["h_emb"].float(), dim=-1)
        floats = batch["floats"]
        drop_prob = self.modality_dropout if modality_dropout is None else float(modality_dropout)
        if self.training and drop_prob > 0.0:
            # Drop f1..f5 and user_embedding per feed only when history is non-empty, forcing history attention.
            has_history = (~batch["h_pad"]).any(dim=1)
            drop = (torch.rand(user.shape[0], device=user.device) < drop_prob) & has_history
            if drop.any():
                floats = floats.masked_fill(drop[:, None, None], 0.0)
                user = user.masked_fill(drop[:, None], 0.0)
        sims = self.similarities(cand, user, hist, batch["h_pad"], batch["h_missing"])

        c_cat = self.category(batch["category"] + 128)
        x = self.candidate(torch.cat([floats, c_cat, cand, batch["c_missing"][..., None], sims], -1))

        h_len = hist.shape[1]
        positions = torch.arange(h_len, device=hist.device).clamp(max=MAX_HISTORY - 1)
        h_cat = self.category(batch["h_category"] + 128)
        memory = (self.history(torch.cat([hist, batch["h_missing"][..., None], h_cat], -1))
                  + self.event_type(batch["h_type"].clamp(0, N_TYPE - 1))
                  + self.event_source(batch["h_source"].clamp(0, N_SOURCE - 1))
                  + self.recency(positions)[None])
        memory = torch.cat([self.user(user)[:, None, :], memory], 1)
        m_pad = F.pad(batch["h_pad"], (1, 0), value=False)

        c_pad = batch["c_pad"]
        self_mask = None if self.candidate_attention else self._diagonal_only(x.shape[1], x.device)
        for layer in self.layers:
            x = layer(x, memory, tgt_mask=self_mask, tgt_key_padding_mask=c_pad, memory_key_padding_mask=m_pad)
        x = self.norm(x)
        pooled = torch.cat([x, sims], -1)
        scores = self.score(pooled).squeeze(-1)
        if return_prob:
            return scores, self.probability(pooled).squeeze(-1)
        return scores

    @staticmethod
    def _diagonal_only(n: int, device) -> torch.Tensor:
        """Attention mask letting each candidate see only itself (no set interaction)."""
        mask = torch.full((n, n), float("-inf"), device=device)
        mask.fill_diagonal_(0.0)
        return mask
