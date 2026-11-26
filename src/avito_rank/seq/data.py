"""Leak-free streaming of oldest-first user histories for HistorySASRec training and inference."""
from pathlib import Path

import numpy as np
import polars as pl
from torch.utils.data import IterableDataset, get_worker_info

from ..features.item_stats import msk_timestamp
from ..loaders.embeddings import load_embeddings

HISTORY_COLUMNS = [
    "history__item_id",
    "history__category_id",
    "history__event_type",
    "history__event_source",
    "history__item_id__embedding_idx",
]


def prepare_oldest_first(
    item_ids: np.ndarray | list,
    categories: np.ndarray | list,
    event_types: np.ndarray | list,
    event_sources: np.ndarray | list,
    emb_indices: np.ndarray | list,
    max_len: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Slice newest `max_len` events from newest-first arrays and reverse to oldest-first `[e_0, ..., e_{L-1}]`."""
    take = slice(0, max_len)
    return (
        np.asarray(item_ids[take], dtype=np.int32)[::-1].copy(),
        np.asarray(categories[take], dtype=np.int16)[::-1].copy(),
        np.asarray(event_types[take], dtype=np.int16)[::-1].copy(),
        np.asarray(event_sources[take], dtype=np.int16)[::-1].copy(),
        np.asarray(emb_indices[take], dtype=np.int32)[::-1].copy(),
    )


def valid_next_item_mask(
    item_ids: np.ndarray,
    emb_indices: np.ndarray,
    lengths: np.ndarray,
    repeat_window: int = 8,
) -> np.ndarray:
    """Boolean `[B, T-1]` mask for causal next-item targets `t -> t+1` with valid emb and no recent repeat."""
    batch, width = item_ids.shape
    if width < 2:
        return np.zeros((batch, 0), dtype=bool)
    mask = np.zeros((batch, width - 1), dtype=bool)
    for b in range(batch):
        length = int(lengths[b])
        if length < 2:
            continue
        ids = item_ids[b, :length]
        eidx = emb_indices[b, :length]
        for t in range(length - 1):
            if eidx[t + 1] < 0:
                continue
            if repeat_window > 0:
                start = max(0, t - repeat_window + 1)
                if ids[t + 1] > 0:
                    if np.any(ids[start : t + 1] == ids[t + 1]):
                        continue
                elif np.any(eidx[start : t + 1] == eidx[t + 1]):
                    continue
            mask[b, t] = True
    return mask


def collate_history_rows(
    rows: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
    table: np.ndarray,
    repeat_window: int = 8,
    include_targets: bool = True,
) -> dict[str, np.ndarray]:
    """Right-pad oldest-first sequences and gather item vectors without touching candidate/impression fields."""
    batch = len(rows)
    lengths = np.array([len(r[0]) for r in rows], dtype=np.int64)
    width = int(lengths.max()) if batch else 0

    item_ids = np.zeros((batch, width), dtype=np.int32)
    cats = np.zeros((batch, width), dtype=np.int16)
    types = np.zeros((batch, width), dtype=np.int16)
    sources = np.zeros((batch, width), dtype=np.int16)
    emb_idx = np.full((batch, width), -1, dtype=np.int32)
    h_emb = np.zeros((batch, width, table.shape[1]), dtype=np.float32)
    h_missing = np.ones((batch, width), dtype=np.float32)

    for b, (ids, cat, et, es, idx) in enumerate(rows):
        n = len(ids)
        if not n:
            continue
        item_ids[b, :n] = ids
        cats[b, :n] = cat
        types[b, :n] = et
        sources[b, :n] = es
        emb_idx[b, :n] = idx
        present = idx >= 0
        if present.any():
            h_emb[b, :n][present] = table[idx[present]]
            h_missing[b, :n][present] = 0.0

    out = {
        "h_emb": h_emb,
        "h_missing": h_missing,
        "h_category": cats,
        "h_type": types,
        "h_source": sources,
        "lengths": lengths,
    }
    if include_targets:
        out["h_item_id"] = item_ids
        out["h_emb_idx"] = emb_idx
        out["valid_target"] = valid_next_item_mask(item_ids, emb_idx, lengths, repeat_window=repeat_window)
    return out


def read_pre_split_histories(path: Path, until_ts: int, max_len: int, min_len: int = 2) -> list[tuple]:
    """Read ONLY timestamp and history__* columns from one train shard strictly before `until_ts`."""
    df = pl.read_parquet(path, columns=["timestamp", *HISTORY_COLUMNS]).filter(
        (pl.col("timestamp") < until_ts) & (pl.col("history__item_id").list.len() >= min_len)
    )
    if df.is_empty():
        return []
    cols = [df[c].to_list() for c in HISTORY_COLUMNS]
    return [
        prepare_oldest_first(ids, cat, et, es, idx, max_len)
        for ids, cat, et, es, idx in zip(*cols)
    ]


class PreSplitHistoryStream(IterableDataset):
    """Streaming pre-split history batches (`timestamp < until`, never reading targets or candidates)."""

    def __init__(
        self,
        paths: list[Path],
        batch_feeds: int = 64,
        max_len: int = 128,
        until: str = "2026-09-17",
        repeat_window: int = 8,
        seed: int = 42,
        infinite: bool = True,
    ):
        self.paths = list(paths)
        self.batch_feeds = int(batch_feeds)
        self.max_len = int(max_len)
        self.until = until
        self.until_ts = msk_timestamp(until)
        self.repeat_window = int(repeat_window)
        self.seed = int(seed)
        self.infinite = bool(infinite)

    def __iter__(self):
        info = get_worker_info()
        worker, workers = (info.id, info.num_workers) if info else (0, 1)
        rng = np.random.default_rng(self.seed + 1000 * worker)
        mine = self.paths[worker::workers]
        table = load_embeddings("train")
        buffer: list[tuple] = []

        while True:
            emitted = False
            for path in rng.permutation(mine):
                rows = read_pre_split_histories(Path(path), self.until_ts, self.max_len, min_len=2)
                if not rows:
                    continue
                order = rng.permutation(len(rows))
                buffer.extend(rows[i] for i in order)
                while len(buffer) >= self.batch_feeds:
                    batch = collate_history_rows(buffer[: self.batch_feeds], table, repeat_window=self.repeat_window)
                    del buffer[: self.batch_feeds]
                    if batch["valid_target"].any():
                        emitted = True
                        yield batch
            if not self.infinite:
                if buffer:
                    batch = collate_history_rows(buffer, table, repeat_window=self.repeat_window)
                    if batch["valid_target"].any():
                        emitted = True
                        yield batch
                break
            if not emitted and not buffer:
                raise ValueError(f"sasrec worker {worker}: no usable pre-split histories in {len(mine)} shards")
