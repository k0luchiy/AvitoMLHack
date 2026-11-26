"""Causal Next-Item Sequential Encoder (HistorySASRec) over chronological history events."""
import math

import torch
from torch import nn
from torch.nn import functional as F

N_CATEGORY = 256  # category_id is int8: +128 shifts into [0, 256)
N_TYPE = 32
N_SOURCE = 32
ITEM_DIM = 128


class ItemAdapter(nn.Module):
    """Residual candidate adapter initialized at zero to preserve dataset embedding geometry."""

    def __init__(self, category_emb: nn.Embedding, cat_dim: int = 16, hidden: int = 64, init_alpha: float = 0.05):
        super().__init__()
        self.category_emb = category_emb
        self.net = nn.Sequential(
            nn.Linear(ITEM_DIM + cat_dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, ITEM_DIM),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)
        self.alpha = nn.Parameter(torch.tensor(float(init_alpha), dtype=torch.float32))

    def forward(self, emb: torch.Tensor, category_id: torch.Tensor) -> torch.Tensor:
        unit = F.normalize(emb.float(), dim=-1)
        cat = self.category_emb((category_id.long() + 128).clamp(0, N_CATEGORY - 1))
        delta = self.net(torch.cat([unit, cat], dim=-1))
        return F.normalize(unit + self.alpha * delta, dim=-1)


class HistorySASRec(nn.Module):
    """Pre-norm causal transformer predicting next-item embeddings from oldest-first history."""

    def __init__(
        self,
        max_len: int = 128,
        d_model: int = 128,
        n_heads: int = 4,
        n_layers: int = 2,
        d_ff: int = 256,
        dropout: float = 0.1,
        use_cat_head: bool = True,
        use_item_adapter: bool = False,
        init_tau: float = 0.07,
    ):
        super().__init__()
        if max_len < 1 or d_model < 1 or n_layers < 1:
            raise ValueError("max_len, d_model and n_layers must be positive")
        self.max_len = int(max_len)
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.n_layers = int(n_layers)
        self.d_ff = int(d_ff)
        self.dropout = float(dropout)
        self.use_cat_head = bool(use_cat_head)
        self.use_item_adapter = bool(use_item_adapter)
        self.init_tau = float(init_tau)

        cat_dim, type_dim, source_dim = 16, 8, 8
        self.cat_emb = nn.Embedding(N_CATEGORY, cat_dim)
        self.type_emb = nn.Embedding(N_TYPE, type_dim)
        self.source_emb = nn.Embedding(N_SOURCE, source_dim)
        in_dim = ITEM_DIM + 1 + cat_dim + type_dim + source_dim
        self.token_proj = nn.Sequential(
            nn.Linear(in_dim, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )
        self.pos_emb = nn.Embedding(self.max_len, d_model)
        self.emb_dropout = nn.Dropout(self.dropout)

        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_ff,
            dropout=self.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=n_layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d_model)
        self.proj_out = nn.Linear(d_model, ITEM_DIM)
        self.cat_head = nn.Linear(d_model, N_CATEGORY) if self.use_cat_head else None
        self.item_adapter = ItemAdapter(self.cat_emb, cat_dim=cat_dim) if self.use_item_adapter else None
        self.logit_scale = nn.Parameter(torch.tensor(math.log(1.0 / self.init_tau), dtype=torch.float32))

    @staticmethod
    def causal_mask(seq_len: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        return torch.full((seq_len, seq_len), float("-inf"), device=device, dtype=dtype).triu(1)

    def encode_sequence(
        self,
        h_emb: torch.Tensor,
        h_missing: torch.Tensor,
        h_category: torch.Tensor,
        h_type: torch.Tensor,
        h_source: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Encode right-padded oldest-first sequences `[B, T, ...]` -> `([B, T, 128], [B, T, 256] | None)`."""
        seq_len = h_emb.shape[1]
        if seq_len > self.max_len:
            raise ValueError(f"sequence length {seq_len} exceeds max_len={self.max_len}")
        emb = F.normalize(h_emb.float(), dim=-1)
        miss = h_missing.float()
        emb = emb.masked_fill(miss[..., None] > 0.5, 0.0)
        cat = self.cat_emb((h_category.long() + 128).clamp(0, N_CATEGORY - 1))
        etype = self.type_emb(h_type.long().clamp(0, N_TYPE - 1))
        esrc = self.source_emb(h_source.long().clamp(0, N_SOURCE - 1))
        x = self.token_proj(torch.cat([emb, miss[..., None], cat, etype, esrc], dim=-1))
        pos = torch.arange(seq_len, device=x.device)
        x = self.emb_dropout(x + self.pos_emb(pos)[None])
        # Right-padding with a strictly causal mask ensures valid tokens 0..L-1 never attend to pads.
        mask = self.causal_mask(seq_len, x.device, x.dtype)
        hidden = self.norm(self.encoder(x, mask=mask))
        seq_vec = F.normalize(self.proj_out(hidden).float(), dim=-1)
        cat_logits = self.cat_head(hidden).float() if self.cat_head is not None else None
        return seq_vec, cat_logits

    def encode_last(
        self,
        h_emb: torch.Tensor,
        h_missing: torch.Tensor,
        h_category: torch.Tensor,
        h_type: torch.Tensor,
        h_source: torch.Tensor,
        lengths: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Encode the final valid token per sequence, returning zeros for empty histories (`lengths == 0`)."""
        batch = h_emb.shape[0]
        seq_out = h_emb.new_zeros((batch, ITEM_DIM), dtype=torch.float32)
        cat_out = h_emb.new_zeros((batch, N_CATEGORY), dtype=torch.float32) if self.cat_head is not None else None
        active = lengths > 0
        if not active.any():
            return seq_out, cat_out
        act_len = lengths[active]
        max_t = int(act_len.max().item())
        vec_seq, cat_seq = self.encode_sequence(
            h_emb[active, :max_t],
            h_missing[active, :max_t],
            h_category[active, :max_t],
            h_type[active, :max_t],
            h_source[active, :max_t],
        )
        rows = torch.arange(vec_seq.shape[0], device=vec_seq.device)
        last = act_len - 1
        seq_out[active] = vec_seq[rows, last]
        if cat_out is not None and cat_seq is not None:
            cat_out[active] = cat_seq[rows, last]
        return seq_out, cat_out

    def encode_candidates(self, cand_emb: torch.Tensor, cand_category: torch.Tensor) -> torch.Tensor:
        """L2-normalized candidate vectors, optionally passed through the residual adapter."""
        if self.item_adapter is not None:
            return self.item_adapter(cand_emb, cand_category)
        return F.normalize(cand_emb.float(), dim=-1)

    def temperature_scale(self) -> torch.Tensor:
        return self.logit_scale.float().clamp(max=math.log(100.0)).exp()

    def config_dict(self) -> dict:
        return {
            "max_len": self.max_len,
            "d_model": self.d_model,
            "n_heads": self.n_heads,
            "n_layers": self.n_layers,
            "d_ff": self.d_ff,
            "dropout": self.dropout,
            "use_cat_head": self.use_cat_head,
            "use_item_adapter": self.use_item_adapter,
            "init_tau": self.init_tau,
        }
