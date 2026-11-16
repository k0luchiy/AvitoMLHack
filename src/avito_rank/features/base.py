"""Per-feed feature blocks.

A block receives a FeedContext (one feed: M candidates, H history events) and
returns {column: array of length M}. Shared heavy intermediates (normalised
embeddings, candidate x history similarity matrix) are computed once per feed
and cached on the context, so blocks stay independent but cheap.
"""
from functools import cached_property

import numpy as np

from ..loaders.embeddings import gather

EPS = 1e-6
DECAY = 0.95 ** np.arange(256, dtype=np.float32)


class FeedContext:
    def __init__(self, row: dict, table: np.ndarray, history_cap: int | None = None):
        if history_cap is not None and history_cap < 0:
            raise ValueError(f"history_cap must be non-negative, got {history_cap}")
        self.row = row
        self.table = table
        self.history_cap = history_cap

    # --- candidates -------------------------------------------------------
    @cached_property
    def m(self) -> int:
        return len(self.row["item_id__embedding_idx"])

    @cached_property
    def _cand(self):
        return gather(self.table, self.row["item_id__embedding_idx"])

    @property
    def cand(self) -> np.ndarray:
        return self._cand[0]

    @property
    def cand_present(self) -> np.ndarray:
        return self._cand[1]

    @cached_property
    def cand_norm(self) -> np.ndarray:
        return np.linalg.norm(self.cand, axis=1)

    @cached_property
    def cand_unit(self) -> np.ndarray:
        return self.cand / np.maximum(self.cand_norm, EPS)[:, None]

    @cached_property
    def categories(self) -> np.ndarray:
        return np.asarray(self.row["category_id"], np.int16)

    # --- user -------------------------------------------------------------
    @cached_property
    def user(self) -> np.ndarray:
        return np.asarray(self.row["user_embedding"], np.float32)

    @cached_property
    def user_norm(self) -> float:
        return float(np.linalg.norm(self.user))

    # --- history ----------------------------------------------------------
    @cached_property
    def h(self) -> int:
        """History length used by all blocks: the full history, or the newest `history_cap` events."""
        full = len(self.row["history__item_id__embedding_idx"])
        return full if self.history_cap is None else min(full, self.history_cap)

    @cached_property
    def _hist(self):
        return gather(self.table, self.row["history__item_id__embedding_idx"][: self.h])

    @property
    def hist_present(self) -> np.ndarray:
        return self._hist[1]

    @cached_property
    def hist_unit(self) -> np.ndarray:
        vectors = self._hist[0]
        return vectors / np.maximum(np.linalg.norm(vectors, axis=1), EPS)[:, None]

    @cached_property
    def event_type(self) -> np.ndarray:
        return np.asarray(self.row["history__event_type"][: self.h], np.int16)

    @cached_property
    def event_source(self) -> np.ndarray:
        return np.asarray(self.row["history__event_source"][: self.h], np.int16)

    @cached_property
    def hist_categories(self) -> np.ndarray:
        return np.asarray(self.row["history__category_id"][: self.h], np.int16)

    @cached_property
    def history_item_ids(self) -> np.ndarray:
        return np.asarray(self.row["history__item_id"][: self.h], np.int64)

    @cached_property
    def sim(self) -> np.ndarray:
        """Cosine candidate x history (M x H); events without embedding get -2."""
        s = self.cand_unit @ self.hist_unit.T
        s[:, ~self.hist_present] = -2.0
        return s

    @cached_property
    def same_category(self) -> np.ndarray:
        """Bool M x H: history event in the candidate's category."""
        return self.categories[:, None] == self.hist_categories[None, :]

    def nan(self) -> np.ndarray:
        return np.full(self.m, np.nan, np.float32)

    def zeros(self) -> np.ndarray:
        return np.zeros(self.m, np.float32)


class FeatureBlock:
    """Subclass, register with @FEATURES.register("name") and implement compute()."""

    def compute(self, ctx: FeedContext) -> dict[str, np.ndarray]:
        raise NotImplementedError
