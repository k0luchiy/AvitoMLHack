"""TabM + PLE tabular ranker (H-064).

Piecewise-linear encoding of numeric features (16 quantile bins by default), a category
embedding and a BatchEnsemble MLP (TabM, Gorishniy et al., ICLR 2025): one shared weight
matrix with k lightweight adapters. The model sees the same candidate table as the GBDT
(`features/tabular.py`), so it is a genuinely different smooth family for blending.
"""
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

N_CATEGORY = 256  # category_id is int8: +128 shifts it into [0, 256)


def fit_bins(values: np.ndarray, bins: int = 16) -> np.ndarray:
    """Quantile boundaries for one numeric feature; at least two finite edges."""
    finite = np.asarray(values, np.float32)
    finite = finite[np.isfinite(finite)]
    if len(finite) == 0:
        return np.array([-1.0, 1.0], np.float32)
    edges = np.unique(np.quantile(finite, np.linspace(0.0, 1.0, bins + 1))).astype(np.float32)
    if len(edges) < 2:
        value = float(edges[0])
        edges = np.array([value - 1e-3, value + 1e-3], np.float32)
    return edges


def piecewise_linear(x: torch.Tensor, edges: torch.Tensor) -> torch.Tensor:
    """[B] -> [B, len(edges)]: linear interpolation between quantile boundaries."""
    z = ((x[:, None] - edges[:-1]) / (edges[1:] - edges[:-1])).clamp(0.0, 1.0)
    return torch.cat([1.0 - z[:, :1], z[:, :-1] - z[:, 1:], z[:, -1:]], dim=-1)


class PLEEncoder(nn.Module):
    def __init__(self, bins: list[np.ndarray]):
        super().__init__()
        self.names = []
        for index, edges in enumerate(bins):
            name = f"edges_{index}"
            self.register_buffer(name, torch.as_tensor(edges, dtype=torch.float32))
            self.names.append(name)

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        return torch.cat([piecewise_linear(values[:, i], getattr(self, name))
                          for i, name in enumerate(self.names)], dim=-1)


class BatchEnsembleLinear(nn.Module):
    """One shared matrix and k rank-1 adapters: x_k = (x * alpha_k) W^T + bias_k."""

    def __init__(self, in_dim: int, out_dim: int, k: int):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(out_dim, in_dim))
        self.bias = nn.Parameter(torch.zeros(k, out_dim))
        self.alpha = nn.Parameter(torch.ones(k, in_dim))
        self.beta = nn.Parameter(torch.ones(k, out_dim))
        nn.init.kaiming_uniform_(self.weight, a=np.sqrt(5))
        nn.init.normal_(self.alpha, mean=1.0, std=0.1)
        nn.init.normal_(self.beta, mean=1.0, std=0.1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 2:  # first layer: [B, in] -> [B, k, out]
            return torch.stack(
                [F.linear(x * self.alpha[i], self.weight, self.bias[i]) * self.beta[i]
                 for i in range(self.alpha.shape[0])], dim=1)
        if x.dim() == 3:  # inside the ensemble chain: [B, k, in] -> [B, k, out]
            return torch.stack(
                [F.linear(x[:, i] * self.alpha[i], self.weight, self.bias[i]) * self.beta[i]
                 for i in range(self.alpha.shape[0])], dim=1)
        raise ValueError(f"BatchEnsembleLinear expects 2D or 3D input, got {x.dim()}D")


class TabMRanker(nn.Module):
    def __init__(self, numeric_bins: list[np.ndarray], n_numeric: int, k: int = 8,
                 hidden: tuple[int, ...] = (256, 128), dropout: float = 0.1,
                 cat_dim: int = 16, n_categories: int = N_CATEGORY,
                 cat_index: int = 0, numeric_index: list[int] | None = None):
        super().__init__()
        self.cat_index = int(cat_index)
        self.numeric_index = list(numeric_index if numeric_index is not None else
                                  [i for i in range(n_numeric + 1) if i != self.cat_index])
        self.ple = PLEEncoder(numeric_bins)
        ple_dim = sum(len(edges) for edges in numeric_bins)
        self.category = nn.Embedding(n_categories, cat_dim)
        in_dim = ple_dim + cat_dim + len(self.numeric_index)
        layers = []
        for width in hidden:
            layers += [BatchEnsembleLinear(in_dim, width, k), nn.GELU(), nn.Dropout(dropout)]
            in_dim = width
        self.layers = nn.Sequential(*layers)
        self.head = BatchEnsembleLinear(in_dim, 1, k)
        self.k = k
        self.hidden = tuple(hidden)
        self.dropout = float(dropout)
        self.cat_dim = int(cat_dim)
        self.n_categories = int(n_categories)

    def forward_all(self, x: torch.Tensor) -> torch.Tensor:
        """[rows, features] -> [rows, k] scores, one per adapter."""
        category = x[:, self.cat_index].long().clamp(0, N_CATEGORY - 1) + 128
        numeric = x[:, self.numeric_index]
        missing = (~torch.isfinite(numeric)).float()
        numeric = torch.nan_to_num(numeric, nan=0.0, posinf=0.0, neginf=0.0)
        hidden = torch.cat([self.ple(numeric), self.category(category), missing], dim=-1)
        hidden = self.layers(hidden)
        return self.head(hidden).squeeze(-1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.forward_all(x).mean(dim=1)

    def predict(self, X: np.ndarray) -> np.ndarray:
        device = next(self.parameters()).device
        self.eval()
        out = np.empty(len(X), np.float32)
        with torch.inference_mode():
            for start in range(0, len(X), 8192):
                batch = torch.as_tensor(X[start:start + 8192], dtype=torch.float32, device=device)
                out[start:start + 8192] = self(batch).float().cpu().numpy()
        return out

    def save(self, folder: Path, features: list[str]) -> None:
        folder.mkdir(parents=True, exist_ok=True)
        torch.save(self.state_dict(), folder / "model.pt")
        meta = {
            "type": "tabm_ranker", "features": list(features), "k": self.k,
            "cat_index": self.cat_index, "numeric_index": self.numeric_index,
            "hidden": list(self.hidden), "dropout": self.dropout, "cat_dim": self.cat_dim,
            "n_categories": self.n_categories,
            "bins": [getattr(self.ple, name).cpu().numpy().tolist() for name in self.ple.names],
        }
        (folder / "model.json").write_text(json.dumps(meta, indent=1))

    @classmethod
    def load(cls, folder: Path) -> "TabMRanker":
        meta = json.loads((Path(folder) / "model.json").read_text())
        bins = [np.asarray(edges, np.float32) for edges in meta["bins"]]
        model = cls(bins, n_numeric=len(meta["numeric_index"]), k=meta["k"],
                    hidden=tuple(meta["hidden"]), dropout=meta["dropout"],
                    cat_dim=meta["cat_dim"], n_categories=meta["n_categories"],
                    cat_index=meta["cat_index"], numeric_index=meta["numeric_index"])
        model.features = meta["features"]
        model.load_state_dict(torch.load(Path(folder) / "model.pt", map_location="cpu",
                                         weights_only=True))
        model.eval()
        return model
