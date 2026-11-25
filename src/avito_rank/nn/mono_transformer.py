"""Single-stack candidate-set transformer with optional synaptic history memory."""
import torch
from torch import nn
from torch.nn import functional as F

from .data import FLOATS, MAX_HISTORY
from .model import N_CATEGORY, N_SOURCE, N_TYPE
from .neuromorphic import NeuromorphicSTM


class TabularEncoder(nn.Module):
    def __init__(self, features, width):
        super().__init__()
        self.input = nn.Sequential(nn.Linear(features * 2, width), nn.LayerNorm(width), nn.GELU())
        self.output = nn.Linear(width, width)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def forward(self, values):
        missing = ~torch.isfinite(values)
        values = torch.nan_to_num(values, nan=0.0, posinf=0.0, neginf=0.0)
        values = values.sign() * torch.log1p(values.abs())
        return self.output(self.input(torch.cat([values, missing.float()], dim=-1)))


class MonoTransformerRanker(nn.Module):
    def __init__(self, width=128, layers=2, heads=4, dropout=0.1,
                 use_neuromorphic=True, history_sees_candidates=False, history_attention=True,
                 stm_slots=8, top_k_events=0, soft_reset=True, tabular_features=0,
                 numeric_bins=None, candidate_attention=True, use_astrocyte=False):
        super().__init__()
        if use_astrocyte and not use_neuromorphic:
            raise ValueError("use_astrocyte requires use_neuromorphic")
        self.width = width
        self.heads = heads
        self.use_neuromorphic = use_neuromorphic
        self.history_sees_candidates = history_sees_candidates
        self.history_attention = history_attention
        self.candidate_attention = candidate_attention
        self.stm_slots = stm_slots
        self.item = nn.Linear(128, width)
        self.user = nn.Linear(128, width)
        self.category = nn.Embedding(N_CATEGORY, width)
        self.event_type = nn.Embedding(N_TYPE, width)
        self.event_source = nn.Embedding(N_SOURCE, width)
        self.recency = nn.Embedding(MAX_HISTORY, width)
        self.history_length = nn.Embedding(MAX_HISTORY + 1, width)
        self.feed_length = nn.Embedding(301, width)
        self.missing = nn.Embedding(2, width)
        self.segment = nn.Embedding(4, width)
        if numeric_bins is None:
            numeric_bins = [[] for _ in range(26)]
        if len(numeric_bins) != 26:
            raise ValueError("numeric_bins must contain boundaries for all 26 numeric inputs")
        self.bin_names = []
        numeric_width = 0
        for index, edges in enumerate(numeric_bins):
            edges = torch.unique(torch.as_tensor(edges, dtype=torch.float32), sorted=True)
            if not torch.isfinite(edges).all():
                raise ValueError("numeric bin boundaries must be finite")
            name = f"numeric_edges_{index}"
            self.register_buffer(name, edges)
            self.bin_names.append(name)
            numeric_width += max(len(edges) - 1, 1)
        self.numeric = nn.Linear(numeric_width, width)
        self.layers = nn.ModuleList(
            nn.TransformerEncoderLayer(width, heads, dim_feedforward=4 * width,
                                       dropout=dropout, batch_first=True, norm_first=True)
            for _ in range(layers))
        self.norm = nn.LayerNorm(width)
        self.score = nn.Sequential(nn.Linear(width + 4, width), nn.GELU(), nn.Linear(width, 1))
        # Optional branches share the same initial transformer and data-independent RNG state.
        with torch.random.fork_rng(devices=[]):
            self.stm = NeuromorphicSTM(width, stm_slots, top_k_events, soft_reset, use_astrocyte) if use_neuromorphic else None
            self.tabular = TabularEncoder(tabular_features, width) if tabular_features else None

    @staticmethod
    def numeric_values(batch):
        cand = F.normalize(torch.nan_to_num(batch["c_emb"].float()), dim=-1)
        cand = cand.masked_fill(batch["c_missing"].bool()[..., None], 0)
        user = F.normalize(torch.nan_to_num(batch["user"].float()), dim=-1)
        hist = F.normalize(torch.nan_to_num(batch["h_emb"].float()), dim=-1)
        hist = hist.masked_fill((batch["h_missing"].bool() | batch["h_pad"])[..., None], 0)
        return MonoTransformerRanker._numeric_values(batch, cand, user, hist)

    @staticmethod
    def _numeric_values(batch, cand, user, hist):
        valid = ~batch["h_pad"] & ~batch["h_missing"].bool()
        sims = torch.einsum("bnd,bhd->bnh", cand, hist)
        to_user = (cand * user[:, None]).sum(-1)
        if hist.shape[1]:
            masked = sims.masked_fill(~valid[:, None], -torch.inf)
            best = masked.max(-1).values
            newest = (~batch["h_pad"]).cumsum(1) <= 16
            recent = masked.masked_fill(~newest[:, None], -torch.inf).max(-1).values
            best = torch.where(torch.isfinite(best), best, 0)
            recent = torch.where(torch.isfinite(recent), recent, 0)
            mean = (sims * valid[:, None]).sum(-1) / valid.sum(-1).clamp_min(1)[:, None]
        else:
            best = torch.zeros_like(to_user)
            mean = torch.zeros_like(to_user)
            recent = torch.zeros_like(to_user)
        same_category = ((batch["category"][:, :, None] == batch["h_category"][:, None])
                         & (batch["category"][:, :, None] >= 0)
                         & ~batch["h_pad"][:, None]).sum(-1).float()
        floats = torch.nan_to_num(batch["floats"].float(), nan=0.0, posinf=0.0, neginf=0.0)
        raw = torch.cat([floats, torch.stack([to_user, best, mean, recent, same_category], -1)], -1)
        # Cosine context excludes candidates without a valid pair.
        selected = raw[..., [0, 1, 2, 3, 4, 5, 6]]
        valid_c = ~batch["c_pad"]
        valid_user = ~batch["c_missing"].bool() & user.ne(0).any(-1)[:, None]
        valid_hist = ~batch["c_missing"].bool() & valid.any(-1)[:, None]
        context_valid = torch.cat([valid_c[..., None].expand(-1, -1, 5),
                                   (valid_c & valid_user)[..., None],
                                   (valid_c & valid_hist)[..., None]], -1)
        relative = MonoTransformerRanker._relative_features(selected, context_valid)
        return torch.cat([raw, relative, valid_user[..., None].float(),
                          valid_hist[..., None].float()], -1)

    @staticmethod
    def _relative_features(values, valid):
        count = valid.sum(1, keepdim=True).clamp_min(1)
        averages = torch.where(valid, values, 0).sum(1, keepdim=True) / count
        left = values[:, :, None, :]
        right = values[:, None, :, :]
        ranks = ((right < left).float() + 0.5 * (right == left).float()) * valid[:, None, :, :]
        ranks = (ranks.sum(2) + 0.5) / count
        return torch.cat([torch.where(valid, values - averages, 0),
                          torch.where(valid, ranks, 0)], -1)

    def _encode_numeric(self, values):
        encoded = []
        for index, name in enumerate(self.bin_names):
            value = values[..., index, None]
            edges = getattr(self, name)
            if edges.numel() < 2:
                encoded.append(value)
            else:
                encoded.append(((value - edges[:-1]) / (edges[1:] - edges[:-1])).clamp(0, 1))
        return torch.cat(encoded, dim=-1)

    def _attention_mask(self, padding, memory_length):
        batch, length = padding.shape
        mask = torch.zeros((batch, length, length), dtype=torch.bool, device=padding.device)
        if not self.history_sees_candidates:
            mask[:, :memory_length, memory_length:] = True
        if not self.history_attention:
            mask[:, :memory_length, :memory_length] = True
            index = torch.arange(memory_length, device=padding.device)
            mask[:, index, index] = False
        if not self.candidate_attention:
            mask[:, memory_length:, memory_length:] = True
            index = torch.arange(memory_length, length, device=padding.device)
            mask[:, index, index] = False
        mask = mask | padding[:, None, :]
        # Padded queries attend the always-present user token, avoiding all-masked softmax.
        mask = mask.masked_fill(padding[:, :, None], True)
        mask[:, :, 0] = torch.where(padding, False, mask[:, :, 0])
        return mask.repeat_interleave(self.heads, dim=0)

    def forward(self, batch):
        cand = F.normalize(torch.nan_to_num(batch["c_emb"].float()), dim=-1)
        cand = cand.masked_fill(batch["c_missing"].bool()[..., None], 0)
        hist = F.normalize(torch.nan_to_num(batch["h_emb"].float()), dim=-1)
        hist = hist.masked_fill((batch["h_missing"].bool() | batch["h_pad"])[..., None], 0)
        user = F.normalize(torch.nan_to_num(batch["user"].float()), dim=-1)
        with torch.autocast(device_type=cand.device.type, enabled=False):
            numeric = self._numeric_values(batch, cand, user, hist)
        c_len = (~batch["c_pad"]).sum(1).clamp(max=300)
        h_len = (~batch["h_pad"]).sum(1).clamp(max=MAX_HISTORY)
        c_tokens = (self.item(cand) + self.category((batch["category"] + 128).clamp(0, N_CATEGORY - 1))
                    + self.missing(batch["c_missing"].long().clamp(0, 1))
                    + self.feed_length(c_len)[:, None] + self.numeric(self._encode_numeric(numeric))
                    + self.segment.weight[3])
        if self.tabular is not None:
            c_tokens = c_tokens + self.tabular(batch["tabular"].float())
        h_pad = batch["h_pad"]
        positions = ((~h_pad).cumsum(1) - 1).clamp(0, MAX_HISTORY - 1)
        h_tokens = (self.item(hist) + self.category((batch["h_category"] + 128).clamp(0, N_CATEGORY - 1))
                    + self.event_type(batch["h_type"].clamp(0, N_TYPE - 1))
                    + self.event_source(batch["h_source"].clamp(0, N_SOURCE - 1))
                    + self.recency(positions) + self.missing(batch["h_missing"].long().clamp(0, 1)))
        if self.stm is not None:
            h_tokens, h_pad = self.stm(h_tokens, h_pad)
            slot_count = min(self.stm_slots, h_tokens.shape[1])
            h_tokens = torch.cat([h_tokens[:, :slot_count] + self.segment.weight[1],
                                  h_tokens[:, slot_count:] + self.segment.weight[2]], dim=1)
        else:
            h_tokens = h_tokens + self.segment.weight[2]
        u_token = self.user(user) + self.history_length(h_len) + self.segment.weight[0]
        sequence = torch.cat([u_token[:, None], h_tokens, c_tokens], 1)
        padding = torch.cat([h_pad.new_zeros((hist.shape[0], 1)), h_pad, batch["c_pad"]], 1)
        memory_length = 1 + h_tokens.shape[1]
        mask = self._attention_mask(padding, memory_length)
        for layer in self.layers:
            sequence = layer(sequence, src_mask=mask)
        candidates = self.norm(sequence[:, memory_length:])
        pooled = torch.cat([candidates, numeric[..., 5:9]], -1)
        return self.score(pooled).squeeze(-1)
