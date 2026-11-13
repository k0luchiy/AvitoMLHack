"""Feeds as tensors for the neural ranker (H-006), read straight from the raw competition shards.

One feed = candidates (f1..f5, category, item embedding) + user embedding + history events
(item embedding, category, event type, event source, recency index 0 = newest). Nothing else:
no IDs, no `pos`, no statistics.

Embeddings are split-local int8 memmaps. A shard's indices (candidates and history) are gathered
once, sorted and de-duplicated (fast sequential-ish reads), into a compact per-shard table; feeds
then point into it. Index -1 (no vector) maps to the zero row 0 of that table.
"""
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl

from ..loaders.embeddings import load_embeddings

FLOATS = ["f1", "f2", "f3", "f4", "f5"]
CANDIDATE = ["item_id", "category_id", *FLOATS, "item_id__embedding_idx"]
HISTORY = ["history__category_id", "history__event_type", "history__event_source", "history__item_id__embedding_idx"]
MAX_HISTORY = 256


@dataclass
class FeedBlock:
    """Feeds of one or more shards in flat arrays; feed k owns rows c_off[k]:c_off[k+1] and h_off[k]:h_off[k+1]."""

    feed_id: np.ndarray       # [F]
    user: np.ndarray          # [F, 128] int8
    c_off: np.ndarray         # [F + 1]
    item_id: np.ndarray       # [C]  (keys only, never a model input)
    floats: np.ndarray        # [C, 5] float32
    category: np.ndarray      # [C] int16
    c_emb: np.ndarray         # [C] int32 row in `table` (0 = missing)
    target: np.ndarray | None  # [C] int8
    h_off: np.ndarray         # [F + 1]
    h_category: np.ndarray    # [H] int16
    h_type: np.ndarray        # [H] int16
    h_source: np.ndarray      # [H] int16
    h_emb: np.ndarray         # [H] int32 row in `table`
    table: np.ndarray         # [U + 1, 128] int8, row 0 = zeros

    def __len__(self) -> int:
        return len(self.feed_id)

    @property
    def sizes(self) -> np.ndarray:
        return np.diff(self.c_off)


def _offsets(lengths: np.ndarray) -> np.ndarray:
    return np.r_[0, np.cumsum(lengths)].astype(np.int64)


def _flat(feeds: pl.DataFrame, col: str, lengths: np.ndarray, dtype) -> np.ndarray:
    """Concatenated list values (empty lists contribute nothing, unlike a plain explode)."""
    values = feeds.select(col).filter(pl.col(col).list.len() > 0).explode(col)[col]
    if len(values) != lengths.sum() or values.null_count():
        raise ValueError(f"{col}: unexpected nulls or list lengths")
    return values.to_numpy().astype(dtype)


def read_feeds(paths: list[Path], split: str) -> FeedBlock:
    has_target = split != "test"
    columns = ["feed_id", "user_embedding", *CANDIDATE, *HISTORY] + (["target"] if has_target else [])
    feeds = pl.concat([pl.read_parquet(p, columns=columns) for p in paths])
    c_len = feeds["item_id"].list.len().to_numpy()
    h_len = feeds["history__item_id__embedding_idx"].list.len().to_numpy()
    if h_len.max(initial=0) > MAX_HISTORY:
        raise ValueError(f"history longer than {MAX_HISTORY}")

    c_idx = _flat(feeds, "item_id__embedding_idx", c_len, np.int64)
    h_idx = _flat(feeds, "history__item_id__embedding_idx", h_len, np.int64)
    every = np.concatenate([c_idx, h_idx])
    unique = np.unique(every[every >= 0])
    table = np.zeros((len(unique) + 1, 128), np.int8)
    if len(unique):
        table[1:] = load_embeddings(split)[unique]

    def local(idx: np.ndarray) -> np.ndarray:
        out = np.zeros(len(idx), np.int32)
        ok = idx >= 0
        out[ok] = np.searchsorted(unique, idx[ok]) + 1
        return out

    return FeedBlock(
        feed_id=feeds["feed_id"].to_numpy(),
        user=np.asarray(feeds["user_embedding"].to_list(), dtype=np.int8).reshape(len(feeds), 128),
        c_off=_offsets(c_len),
        item_id=_flat(feeds, "item_id", c_len, np.int32),
        floats=np.stack([_flat(feeds, c, c_len, np.float32) for c in FLOATS], axis=1),
        category=_flat(feeds, "category_id", c_len, np.int16),
        c_emb=local(c_idx),
        target=_flat(feeds, "target", c_len, np.int8) if has_target else None,
        h_off=_offsets(h_len),
        h_category=_flat(feeds, "history__category_id", h_len, np.int16),
        h_type=_flat(feeds, "history__event_type", h_len, np.int16),
        h_source=_flat(feeds, "history__event_source", h_len, np.int16),
        h_emb=local(h_idx),
        table=table,
    )


def select_rows(block: FeedBlock, feed: int, neg_per_feed: int, rng: np.random.Generator | None) -> np.ndarray:
    """Candidate rows of a feed: all (eval) or all positives + up to `neg_per_feed` random negatives (train)."""
    rows = np.arange(block.c_off[feed], block.c_off[feed + 1])
    if rng is None or not neg_per_feed:
        return rows
    target = block.target[rows]
    neg = rows[target == 0]
    if len(neg) > neg_per_feed:
        neg = rng.choice(neg, neg_per_feed, replace=False)
    return np.sort(np.concatenate([rows[target == 1], neg]))


def collate(block: FeedBlock, feeds: np.ndarray, neg_per_feed: int = 0, rng: np.random.Generator | None = None) -> dict:
    """Padded numpy batch for feeds (indices into the block). Padding masks: True = pad."""
    picked = [select_rows(block, k, neg_per_feed, rng) for k in feeds]
    n = max(len(r) for r in picked)
    h_sizes = block.h_off[feeds + 1] - block.h_off[feeds]
    h = max(int(h_sizes.max()), 1)
    b = len(feeds)
    out = {
        "floats": np.zeros((b, n, len(FLOATS)), np.float32),
        "category": np.zeros((b, n), np.int64),
        "c_emb": np.zeros((b, n, 128), np.int8),
        "c_missing": np.zeros((b, n), np.float32),
        "c_pad": np.ones((b, n), bool),
        "h_emb": np.zeros((b, h, 128), np.int8),
        "h_category": np.zeros((b, h), np.int64),
        "h_type": np.zeros((b, h), np.int64),
        "h_source": np.zeros((b, h), np.int64),
        "h_missing": np.zeros((b, h), np.float32),
        "h_pad": np.ones((b, h), bool),
        "target": np.zeros((b, n), np.float32),
        "rows": np.full((b, n), -1, np.int64),
    }
    out["user"] = block.user[feeds]  # int8; user rows are never missing (zeros at worst)
    for i, (k, rows) in enumerate(zip(feeds, picked)):
        m = len(rows)
        out["floats"][i, :m] = block.floats[rows]
        out["category"][i, :m] = block.category[rows]
        emb = block.c_emb[rows]
        out["c_emb"][i, :m] = block.table[emb]
        out["c_missing"][i, :m] = emb == 0
        out["c_pad"][i, :m] = False
        out["rows"][i, :m] = rows
        if block.target is not None:
            out["target"][i, :m] = block.target[rows]
        hs = slice(block.h_off[k], block.h_off[k + 1])
        hm = hs.stop - hs.start
        if hm:
            emb = block.h_emb[hs]
            out["h_emb"][i, :hm] = block.table[emb]
            out["h_missing"][i, :hm] = emb == 0
            out["h_category"][i, :hm] = block.h_category[hs]
            out["h_type"][i, :hm] = block.h_type[hs]
            out["h_source"][i, :hm] = block.h_source[hs]
            out["h_pad"][i, :hm] = False
    return out
