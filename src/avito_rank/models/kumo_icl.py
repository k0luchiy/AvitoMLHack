"""NVIDIA Kumo Relational as an in-context ranker (H-039).

Kumo Relational (open weights `nvidia/Kumo-Relational`, package `structured-data-models`, extra `kumo`)
is a pretrained in-context model: it is not trained, it reads labelled example rows ("context") and
returns class probabilities for query rows. Here "fit" only stores context draws:

  * whole feeds of the fit data, in random order: all positives + up to `neg_per_feed` random negatives,
    until `context_rows` rows (at least one positive and one negative are required);
  * `draws` independent draws; the score of a row is the mean logit P(target=1) over the draws.

Used inside CV on val (training/cv.py): the context of a fold comes only from the other folds' feeds,
so a query feed never sees its own labels. Rows are passed one row per task entity with no related
rows (`num_hops=0`): every feature column is numerical (the open model takes numerical and datetime
features only). `test_draws` draws are used by predict() after loading (test is 2.9M rows; scoring
all draws of all folds would take hours); the val OOF score of the run uses all `draws`.

Pinned versions: package 0.2.1 loads weights revision v1.0.1 (OpenMDW-1.1). Runs locally only.
"""
import json
from pathlib import Path

import numpy as np

from ..core.registry import MODELS
from .base import RankingModel


def sample_context(y: np.ndarray, groups: np.ndarray, rows: int, neg_per_feed: int,
                   rng: np.random.Generator) -> np.ndarray:
    """Sorted row indices of one context draw: whole feeds in random order, all positives + up to
    `neg_per_feed` random negatives per feed, stopping before `rows` would be exceeded."""
    starts = np.r_[0, np.cumsum(groups)[:-1]]
    picked, total = [], 0
    for j in rng.permutation(len(groups)):
        idx = np.arange(starts[j], starts[j] + groups[j])
        pos, neg = idx[y[idx] > 0], idx[y[idx] <= 0]
        take = np.r_[pos, rng.choice(neg, min(neg_per_feed, len(neg)), replace=False)]
        if total + len(take) > rows:
            if total:
                break
            continue
        picked.append(take)
        total += len(take)
    if not picked:
        raise ValueError(f"kumo_icl: no feed fits into context_rows={rows}")
    out = np.sort(np.concatenate(picked))
    if len(np.unique(y[out] > 0)) < 2:
        raise ValueError("kumo_icl: a context draw needs both positives and negatives")
    return out


def _sdm():
    try:
        import sdm
        import torch
        from sdm.models import KumoRelational
    except ImportError as err:  # pragma: no cover - depends on the environment
        raise ImportError("kumo_icl needs the `kumo` extra: uv sync --extra kumo") from err
    return sdm, torch, KumoRelational


@MODELS.register("kumo_icl")
class KumoICL(RankingModel):
    def __init__(self, context_rows: int = 10_000, neg_per_feed: int = 20, draws: int = 8, test_draws: int = 2,
                 seed: int = 0, chunk: int = 20_000, device: str = "cuda", fp16: bool = True):
        self.context_rows, self.neg_per_feed, self.draws = context_rows, neg_per_feed, draws
        self.test_draws, self.seed, self.chunk, self.device, self.fp16 = test_draws, seed, chunk, device, fp16
        self.features: list[str] = []
        self.contexts: list[tuple[np.ndarray, np.ndarray]] = []  # (X, y) per draw
        self.best_iteration = 0
        self._model = None

    # --- fit: store context draws, score the held-out rows once ------------------------------
    def fit(self, X, y, groups, features, runner):
        self.features = list(features)
        rng = np.random.default_rng(self.seed)
        y = np.asarray(y)
        self.contexts = []
        for _ in range(self.draws):
            rows = sample_context(y, np.asarray(groups), self.context_rows, self.neg_per_feed, rng)
            self.contexts.append((np.asarray(X[rows], np.float32), (y[rows] > 0).astype(np.int64)))
        runner.evaluate(0, lambda data: self._score(data, self.draws))
        self.best_iteration = 0

    def predict(self, X):
        return self._score(X, self.test_draws)

    # --- scoring -------------------------------------------------------------------------------
    def _net(self):
        if self._model is None:
            _, _, KumoRelational = _sdm()
            self._model = KumoRelational(task="classification", device=self.device)
        return self._model

    def _tables(self, X, y=None):
        sdm, _, _ = _sdm()
        ids = np.arange(len(X), dtype=np.int64)
        cols = {"row_id": ids, **{f"x{j}": X[:, j] for j in range(X.shape[1])}}
        stypes = {"row_id": "id", **{f"x{j}": "numerical" for j in range(X.shape[1])}}
        x = sdm.TableTensor.from_columns(cols, stypes=stypes, device=self.device)
        entity = sdm.TableTensor.from_columns({"row_id": ids}, stypes={"row_id": "id"}, device=self.device)
        related = sdm.RelatedTables(tables={"rows": entity}, relationships=[],
                                    task_links=[dict(task_columns="row_id", table="rows", table_columns="row_id")])
        target = None if y is None else sdm.TableTensor.from_columns(
            {"target": y}, stypes={"target": "categorical"}, device=self.device)
        return x, target, related

    def _score(self, X, draws: int) -> np.ndarray:
        sdm, torch, _ = _sdm()
        net = self._net()
        X = np.asarray(X, np.float32)
        total = np.zeros(len(X), np.float64)
        for Xc, yc in self.contexts[:draws]:
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=self.fp16), torch.no_grad():
                xc, tc, rc = self._tables(Xc, yc)
                net.fit(xc, tc, rc, num_hops=0)
                for a in range(0, len(X), self.chunk):
                    xq, _, rq = self._tables(X[a:a + self.chunk])
                    out = net.predict(xq, rq)
                    one = list(out.columns[sdm.Stype.numerical]).index("1")
                    p = out.numerical[..., one].float().clamp(1e-6, 1 - 1e-6)
                    total[a:a + self.chunk] += torch.log(p / (1 - p)).double().cpu().numpy()
            net.clear()
        return (total / max(1, min(draws, len(self.contexts)))).astype(np.float32)

    # --- persistence -------------------------------------------------------------------------------
    def save(self, folder: Path):
        folder.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(folder / "contexts.npz",
                            **{f"X{k}": c[0] for k, c in enumerate(self.contexts)},
                            **{f"y{k}": c[1] for k, c in enumerate(self.contexts)})
        meta = {"type": "kumo_icl", "features": self.features, "draws": len(self.contexts),
                "params": dict(context_rows=self.context_rows, neg_per_feed=self.neg_per_feed, draws=self.draws,
                               test_draws=self.test_draws, seed=self.seed, chunk=self.chunk,
                               device=self.device, fp16=self.fp16)}
        (folder / "model.json").write_text(json.dumps(meta, indent=1))

    @classmethod
    def load(cls, folder: Path):
        meta = json.loads((folder / "model.json").read_text())
        model = cls(**meta["params"])
        model.features = meta["features"]
        data = np.load(folder / "contexts.npz")
        model.contexts = [(data[f"X{k}"], data[f"y{k}"]) for k in range(meta["draws"])]
        return model

    def feature_importance(self) -> dict[str, float]:
        return {}
