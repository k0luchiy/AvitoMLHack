"""Shared building blocks for inductive neural ranking architectures."""
import torch
from torch import nn
from torch.nn import functional as F

N_CATEGORIES = 54  # category ids 0..53
# Base: f1..f5 (5), to_user, best, mean, recent8, h_max_s1, h_top5_mean, cc_max, cc_mean (8),
# same_category, cat_share_feed (2) -> 15.
# Context: 13 continuous -> _dm (13) + _rk (13) = 26; 10 key -> gapcat (10); 4 validity flags -> 55.
_CONT_INDICES = tuple(range(13))
_GAPCAT_INDICES = (0, 1, 2, 3, 4, 5, 6, 9, 10, 11)
N_NUMERIC_FEATURES = 15 + 2 * len(_CONT_INDICES) + len(_GAPCAT_INDICES) + 4  # 55
_PAIR_CHUNK = 64  # cap [B, N, N] / [B, N, H] intermediates at ~5 MB each
# Skip scalars in self.score: (to_user, best, h_max_s1, h_top5_mean, cc_max) + their _rk.
_SKIP_BASE = (5, 6, 9, 10, 11)
_RK_OFFSET = 15 + len(_CONT_INDICES)
SKIP_INDICES = (*_SKIP_BASE, *(_RK_OFFSET + i for i in _SKIP_BASE))
N_SKIP_SCALARS = len(SKIP_INDICES)  # 10


class RMSNorm(nn.Module):
    """Root-mean-square layer normalisation computed in FP32."""

    def __init__(self, width: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(width))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm = x.float().pow(2).mean(-1, keepdim=True).add(self.eps).rsqrt()
        return (x.float() * norm).to(x.dtype) * self.weight


class SwiGLU(nn.Module):
    """SwiGLU feed-forward block with 8/3 * width hidden size aligned to 32."""

    def __init__(self, width: int, dropout: float = 0.1):
        super().__init__()
        hidden = ((int(width * 8 / 3) + 31) // 32) * 32
        self.w12 = nn.Linear(width, 2 * hidden)
        self.w3 = nn.Linear(hidden, width)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1, x2 = self.w12(x).chunk(2, dim=-1)
        return self.w3(self.dropout(F.silu(x1) * x2))


class TabularEncoder(nn.Module):
    """Signed log1p + explicit missing mask + 2-layer MLP for heavy-tailed tabular features.

    Zero-initialised output preserves content-only predictions at step 0.
    Optional row_dropout masks entire candidate rows as missing during training
    to mirror test-time cold-start items.
    """

    def __init__(self, features: int, width: int, row_dropout: float = 0.0):
        super().__init__()
        if not 0.0 <= float(row_dropout) <= 1.0:
            raise ValueError(f"row_dropout must be in [0, 1], got {row_dropout}")
        self.row_dropout = float(row_dropout)
        self.input = nn.Sequential(nn.Linear(features * 2, width), nn.LayerNorm(width), nn.GELU())
        self.output = nn.Linear(width, width)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        missing = ~torch.isfinite(values)
        if self.training and self.row_dropout > 0.0:
            drop = torch.rand(values.shape[:-1], device=values.device) < self.row_dropout
            missing = missing | drop[..., None]
        clean = torch.where(missing, torch.zeros_like(values), values)
        clean = clean.sign() * torch.log1p(clean.abs())
        return self.output(self.input(torch.cat([clean, missing.float()], dim=-1)))


class PiecewiseLinearEncoder(nn.Module):
    """Vectorized FP32 PLE-16 encoding with a zero-initialised 2-layer MLP."""

    def __init__(self, features: int, width: int, n_bins: int = 16, bins=None):
        super().__init__()
        self.features = features
        self.n_bins = n_bins
        self.register_buffer("edges", self._prepare_edges(features, n_bins, bins))
        self.input = nn.Sequential(nn.Linear(features * n_bins, width), nn.LayerNorm(width), nn.GELU())
        self.output = nn.Linear(width, width)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    @staticmethod
    def _prepare_edges(features: int, n_bins: int, bins) -> torch.Tensor:
        if bins is None:
            return torch.linspace(0.0, 1.0, n_bins + 1).unsqueeze(0).expand(features, -1).clone()
        if len(bins) != features:
            raise ValueError(f"numeric_bins must have {features} entries, got {len(bins)}")
        rows = []
        for entry in bins:
            row = torch.as_tensor(entry, dtype=torch.float32)
            if row.numel() == 0:
                row = torch.linspace(0.0, 1.0, n_bins + 1)
            else:
                if not torch.isfinite(row).all():
                    raise ValueError("numeric bin boundaries must be finite")
                row = torch.sort(row).values
                if row.numel() < n_bins + 1:
                    pad = row[-1:].expand(n_bins + 1 - row.numel())
                    row = torch.cat([row, pad], dim=0)
                elif row.numel() > n_bins + 1:
                    raise ValueError(f"expected at most {n_bins + 1} bin boundaries, got {row.numel()}")
            rows.append(row)
        return torch.stack(rows, dim=0)

    def encode(self, values: torch.Tensor) -> torch.Tensor:
        with torch.autocast(device_type=values.device.type, enabled=False):
            vals = torch.nan_to_num(values.float(), nan=0.0, posinf=0.0, neginf=0.0)
            left = self.edges[:, :-1]
            width = self.edges[:, 1:] - left
            active = width > 1e-12
            encoded = ((vals[..., None] - left) / width.clamp_min(1e-12)).clamp(0.0, 1.0)
            encoded = torch.where(active, encoded, 0.0)
            has_bins = active.any(dim=-1)
            if not has_bins.all():
                encoded[..., ~has_bins, 0] = vals[..., ~has_bins]
            return encoded.reshape(*vals.shape[:-1], self.features * self.n_bins)

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        encoded = self.encode(values)
        return self.output(self.input(encoded.to(self.input[0].weight.dtype)))


def _feed_dm_rk(values: torch.Tensor, valid: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute within-feed mean-deviation (_dm) and normalized rank (_rk) in O(B * N log N)."""
    v = values.float()
    count = valid.sum(dim=1, keepdim=True).clamp_min(1).float()
    mean = torch.where(valid, v, 0.0).sum(dim=1, keepdim=True) / count
    dm = torch.where(valid, v - mean, float("nan"))

    v_masked = v.masked_fill(~valid, float("inf")).contiguous()
    sorted_v, _ = v_masked.sort(dim=-1)
    left_idx = torch.searchsorted(sorted_v, v_masked, right=False)
    right_idx = torch.searchsorted(sorted_v, v_masked, right=True)
    rank = (0.5 * (left_idx + right_idx) + 0.5) / count
    rk = torch.where(valid, rank, float("nan"))
    return dm, rk


class AgingAwareTabularEncoder(nn.Module):
    """Independent cf/it/gd1 dropout during training with exact on-the-fly _dm/_rk recomputation."""

    def __init__(
        self,
        tabular_columns: tuple[str, ...],
        width: int,
        cf_dropout: float = 0.35,
        it_dropout: float = 0.20,
        gd1_dropout: float = 0.25,
        nonzero_cf_coverage: bool = False,
        mask_cf_on_empty_hist: bool = False,
    ):
        super().__init__()
        self.columns = tuple(tabular_columns)
        self.cf_dropout = float(cf_dropout)
        self.it_dropout = float(it_dropout)
        self.gd1_dropout = float(gd1_dropout)
        self.nonzero_cf_coverage = bool(nonzero_cf_coverage)
        self.mask_cf_on_empty_hist = bool(mask_cf_on_empty_hist)

        name_to_idx = {name: i for i, name in enumerate(self.columns)}
        self.it_idx = [i for i, c in enumerate(self.columns) if c.startswith("it_")]
        self.cf_idx = [i for i, c in enumerate(self.columns) if c.startswith("cf_")]
        self.cf_raw_idx = [i for i in self.cf_idx if not self.columns[i].endswith(("_dm", "_rk"))]
        self.gd1_idx = [i for i, c in enumerate(self.columns) if c.startswith("gd1_")]

        # Group derived (_dm, _rk) columns by their base column to compute each O(N log N) rank once.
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

    def prepare_inputs(
        self,
        values: torch.Tensor,
        c_pad: torch.Tensor,
        h_empty: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Apply empty-history/block-wise aging dropout, recompute _dm/_rk, and return (encoded, cov)."""
        with torch.autocast(device_type=values.device.type, enabled=False):
            v = values.float().clone()
            if self.mask_cf_on_empty_hist and h_empty is not None and self.cf_idx:
                v[:, :, self.cf_idx] = v[:, :, self.cf_idx].masked_fill(
                    h_empty.bool()[:, None, None], float("nan")
                )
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

            if self.nonzero_cf_coverage and self.cf_raw_idx:
                has_cf = ((~missing[:, :, self.cf_raw_idx]) & (v[:, :, self.cf_raw_idx] > 0.0)).any(dim=-1).float()
            else:
                has_cf = _has(self.cf_idx)

            cov = torch.stack([_has(self.it_idx), has_cf, _has(self.gd1_idx)], dim=-1)
            encoded = torch.cat([clean, missing.float()], dim=-1)
        return encoded, cov

    def forward(
        self,
        values: torch.Tensor,
        c_pad: torch.Tensor,
        h_empty: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        encoded, cov = self.prepare_inputs(values, c_pad, h_empty=h_empty)
        return self.output(self.input(encoded.to(self.input[0].weight.dtype))), cov


def normalize_pointwise_mode(pointwise) -> str:
    if pointwise is False or pointwise is None or pointwise == "softmax":
        return "softmax"
    if pointwise is True or pointwise == "hstu":
        return "hstu"
    if pointwise == "softplus":
        return "softplus"
    raise ValueError(f"Unsupported pointwise mode: {pointwise!r}")


def normalize_feed_vectors(batch: dict) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """L2-normalise candidate, history and user vectors in FP32 with missing/padded slots zeroed."""
    c_emb = F.normalize(torch.nan_to_num(batch["c_emb"].float()), dim=-1)
    c_emb = c_emb.masked_fill((batch["c_missing"].bool() | batch["c_pad"])[..., None], 0.0)
    h_emb = F.normalize(torch.nan_to_num(batch["h_emb"].float()), dim=-1)
    h_emb = h_emb.masked_fill((batch["h_missing"].bool() | batch["h_pad"])[..., None], 0.0)
    user = F.normalize(torch.nan_to_num(batch["user"].float()), dim=-1)
    return c_emb, h_emb, user


def init_token_scales(item: nn.Linear, user: nn.Linear, embeddings) -> None:
    """Match unit-norm dense projections (0.25 std) against compact discrete embeddings (0.05 std)."""
    nn.init.normal_(item.weight, std=0.25)
    nn.init.normal_(user.weight, std=0.25)
    for emb in embeddings:
        nn.init.normal_(emb.weight, std=0.05)


def _relative_feed_features(values: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    """Exact O(B * N log N * F) mean-deviation (_dm) and tie-averaged rank (_rk) in FP32.

    Invalid entries go to +inf at the end of each sorted row, so they never shift the
    ranks of valid candidates. The average-rank formula is identical to the former
    pairwise reference: `(count(< x) + 0.5 * count(== x) + 0.5) / count_valid`, because
    `left_idx == count(< x)` and `right_idx == count(<= x)`."""
    v = values.float()
    count = valid.sum(dim=1, keepdim=True).clamp_min(1).float()
    averages = torch.where(valid, v, 0.0).sum(dim=1, keepdim=True) / count

    vt = v.transpose(1, 2).contiguous()  # [B, F, N]
    valid_t = valid.transpose(1, 2)
    vt_masked = vt.masked_fill(~valid_t, float("inf"))
    sorted_v, _ = vt_masked.sort(dim=-1)

    left_idx = torch.searchsorted(sorted_v, vt_masked, right=False)
    right_idx = torch.searchsorted(sorted_v, vt_masked, right=True)
    ranks_t = (0.5 * (left_idx + right_idx) + 0.5) / count.transpose(1, 2)
    ranks = torch.where(valid, ranks_t.transpose(1, 2), 0.0)
    return torch.cat([torch.where(valid, v - averages, 0.0), ranks], dim=-1)


def _category_gap_features(values: torch.Tensor, valid: torch.Tensor,
                           category: torch.Tensor, valid_cat: torch.Tensor) -> torch.Tensor:
    """x - max(x) within (feed, category); 0.0 for unknown/padded/single-candidate entries (H-059)."""
    b, _, k = values.shape
    valid_both = valid & valid_cat[..., None]
    cat_idx = category.clamp(0, N_CATEGORIES - 1).long()
    idx = cat_idx[:, :, None].expand(-1, -1, k)
    cat_max = torch.full((b, N_CATEGORIES, k), float("-inf"), device=values.device, dtype=torch.float32)
    src = torch.where(valid_both, values, float("-inf"))
    cat_max.scatter_reduce_(1, idx, src, reduce="amax", include_self=True)
    leader = cat_max.gather(1, idx)
    return torch.where(valid_both & torch.isfinite(leader), values - leader, 0.0)


@torch.no_grad()
def compute_feed_numeric_features(
    batch: dict,
    cand: torch.Tensor | None = None,
    user: torch.Tensor | None = None,
    hist: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Strict-FP32 in-feed numeric/context features [B, C, 55] and skip scalars [B, C, 10]."""
    device = batch["c_pad"].device
    with torch.autocast(device_type=device.type, enabled=False):
        if cand is None or user is None or hist is None:
            cand, hist, user = normalize_feed_vectors(batch)
        c_pad, h_pad = batch["c_pad"], batch["h_pad"]
        c_valid = ~c_pad
        valid_c_emb = c_valid & ~batch["c_missing"].bool()
        valid_h_emb = (~h_pad) & ~batch["h_missing"].bool()
        valid_user_vec = user.ne(0).any(-1)
        valid_user = valid_c_emb & valid_user_vec[:, None]
        valid_hist = valid_c_emb & valid_h_emb.any(-1)[:, None]

        raw_floats = batch["floats"].float()
        floats_valid = torch.isfinite(raw_floats) & c_valid[..., None]
        floats = torch.where(floats_valid, raw_floats, 0.0)

        to_user = torch.where(valid_user, (cand * user[:, None, :]).sum(-1), 0.0)

        c_len = c_pad.shape[1]
        h_len = hist.shape[1]
        zeros = torch.zeros_like(to_user)
        best = mean = recent8 = h_max_s1 = h_top5_mean = zeros
        has_r8 = has_s1 = torch.zeros_like(valid_user)
        if h_len > 0:
            # Chunk over candidates so no [B, N, H] tensor is materialised for the whole feed.
            newest8 = (~h_pad) & ((~h_pad).cumsum(1) <= 8)
            valid_r8 = valid_h_emb & newest8
            has_r8 = valid_c_emb & valid_r8.any(-1)[:, None]
            valid_s1 = valid_h_emb & (batch["h_source"] == 1)
            has_s1 = valid_c_emb & valid_s1.any(-1)[:, None]
            k_top = min(5, h_len)
            h_count = valid_h_emb.sum(-1).clamp_min(1)[:, None]
            best = torch.empty_like(to_user)
            mean = torch.empty_like(to_user)
            recent8 = torch.empty_like(to_user)
            h_max_s1 = torch.empty_like(to_user)
            h_top5_mean = torch.empty_like(to_user)
            for start in range(0, c_len, _PAIR_CHUNK):
                end = min(start + _PAIR_CHUNK, c_len)
                sims = cand[:, start:end] @ hist.transpose(1, 2)  # [B, chunk, H]
                valid = valid_h_emb[:, None, :]
                masked = sims.masked_fill(~valid, -2.0)
                best[:, start:end] = torch.where(
                    valid_hist[:, start:end], masked.max(-1).values, 0.0)
                mean[:, start:end] = torch.where(
                    valid_hist[:, start:end], (sims * valid).sum(-1) / h_count, 0.0)
                recent8[:, start:end] = torch.where(
                    has_r8[:, start:end],
                    sims.masked_fill(~valid_r8[:, None, :], -2.0).max(-1).values,
                    0.0,
                )
                h_max_s1[:, start:end] = torch.where(
                    has_s1[:, start:end],
                    sims.masked_fill(~valid_s1[:, None, :], -2.0).max(-1).values,
                    0.0,
                )
                top_vals, _ = masked.topk(k_top, dim=-1)
                top_ok = top_vals > -1.5
                h_top5_mean[:, start:end] = torch.where(
                    valid_hist[:, start:end],
                    torch.where(top_ok, top_vals, 0.0).sum(-1) / top_ok.sum(-1).clamp_min(1),
                    0.0,
                )

        # Candidate-candidate cosine stats in row chunks: no [B, N, N] feature-wide tensor.
        eye_c = torch.eye(c_len, dtype=torch.bool, device=device)
        other_ok = valid_c_emb[:, None, :] & ~eye_c[None, :, :]
        valid_cc = valid_c_emb & (valid_c_emb.sum(-1, keepdim=True) >= 2)
        other_count = other_ok.sum(-1).clamp_min(1)
        cc_max = torch.empty_like(to_user)
        cc_sum = torch.empty_like(to_user)
        for start in range(0, c_len, _PAIR_CHUNK):
            end = min(start + _PAIR_CHUNK, c_len)
            sims = cand[:, start:end] @ cand.transpose(1, 2)  # [B, chunk, C]
            pair_ok = other_ok[:, start:end]
            cc_max[:, start:end] = sims.masked_fill(~pair_ok, -2.0).max(-1).values
            cc_sum[:, start:end] = torch.where(pair_ok, sims, 0.0).sum(-1)
        cc_max = torch.where(valid_cc, cc_max, 0.0)
        cc_mean = torch.where(valid_cc, cc_sum / other_count, 0.0)

        cat = batch["category"]
        h_cat = batch["h_category"]
        valid_cat = c_valid & (cat >= 0) & (cat < N_CATEGORIES)
        h_valid_cat = (~h_pad) & (h_cat >= 0) & (h_cat < N_CATEGORIES)
        same_category = (
            (cat[:, :, None] == h_cat[:, None, :]) & valid_cat[:, :, None] & h_valid_cat[:, None, :]
        ).sum(-1).float()
        c_hot = F.one_hot(cat.clamp(0, N_CATEGORIES - 1).long(), N_CATEGORIES).float() * valid_cat[..., None].float()
        cat_share_feed = (c_hot * c_hot.sum(1, keepdim=True)).sum(-1) / c_valid.sum(1, keepdim=True).clamp_min(1)

        base = torch.cat([
            floats,
            torch.stack([to_user, best, mean, recent8, h_max_s1, h_top5_mean,
                         cc_max, cc_mean, same_category, cat_share_feed], dim=-1),
        ], dim=-1)
        cont_valid = torch.cat([
            floats_valid,
            torch.stack([valid_user, valid_hist, valid_hist, has_r8, has_s1,
                         valid_hist, valid_cc, valid_cc], dim=-1),
        ], dim=-1)
        relative = _relative_feed_features(base[..., _CONT_INDICES], cont_valid)
        gapcat = _category_gap_features(
            base[..., _GAPCAT_INDICES],
            cont_valid[..., _GAPCAT_INDICES],
            cat, valid_cat,
        )
        flags = torch.stack([
            valid_user.float(), valid_hist.float(), has_s1.float(), valid_cc.float(),
        ], dim=-1)
        numeric = torch.cat([base, relative, gapcat, flags], dim=-1)
        numeric = numeric.masked_fill(c_pad[..., None], 0.0)
        return numeric, numeric[..., SKIP_INDICES]


def feed_numeric_values(batch: dict) -> torch.Tensor:
    """Numeric tensor only (for fit_numeric_bins)."""
    numeric, _ = compute_feed_numeric_features(batch)
    return numeric
