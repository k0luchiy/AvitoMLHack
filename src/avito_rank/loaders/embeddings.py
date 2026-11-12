"""Item embedding tables: int8 memmap per split. Index -1 means "no embedding".

Never index the memmap with -1 directly: NumPy silently returns the last row.
Indices are split-local; item_id is the only key shared across splits.
"""
import json
from functools import lru_cache

import numpy as np

from ..core.paths import data_dir

DIM = 128


@lru_cache(maxsize=None)
def load_embeddings(split: str) -> np.memmap:
    folder = data_dir() / split / "item_embeddings"
    meta = json.loads((folder / "data.meta").read_text())
    return np.memmap(folder / "data.memmap", mode="r", dtype=meta["dtype"], shape=tuple(meta["shape"]), order=meta["order"])


def gather(table: np.ndarray, indices) -> tuple[np.ndarray, np.ndarray]:
    """Rows as float32 (missing rows are zeros) and the presence mask."""
    indices = np.asarray(indices, dtype=np.int64)
    present = indices >= 0
    out = np.zeros((len(indices), table.shape[1]), dtype=np.float32)
    if present.any():
        out[present] = table[indices[present]]
    return out, present
