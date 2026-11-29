"""Load full feeds and optional candidate features for neural ranking.

Embeddings use split-local memmaps and -1 maps to the zero row. Optional cached
features are joined to raw candidates by key, preserving candidate order and
enforcing train-only holdout windows for collaborative inputs.
"""
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
import polars as pl

from ..loaders.embeddings import load_embeddings
from ..core.paths import feature_dir
from ..features.covis import covis_train_from
from ..features.gd1 import COLUMNS as GD1_COLUMNS, gd1_train_from
from ..features.item_stats import item_stats_path
from ..features.sid import COLUMNS as SID1_COLUMNS, sid_train_from
from ..features.tabular import _date_filter
from ..loaders.reader import impression_files

FLOATS = ["f1", "f2", "f3", "f4", "f5"]
CANDIDATE = ["item_id", "category_id", *FLOATS, "item_id__embedding_idx"]
HISTORY = ["history__category_id", "history__event_type", "history__event_source", "history__item_id__embedding_idx"]
MAX_HISTORY = 256
COLLAB_COLUMNS = ("it_n", "it_pos", "it_ctr", "it_pos_mean", "it_top10",
                  "cf_sum", "cf_rec", "cf_max", "cf_nh", "cf_own")
# Explicitly restrict model inputs to known train-safe derived features.
V1_COLUMNS = frozenset((
    "dot", "cos", "item_norm", "user_norm", "emb_missing", "cc_mean", "cc_max",
    "cos_feed_centroid", "hist_len", "h_max", "h_max8", "h_wmean", "h_top5",
    "h_centroid", "h_centroid16", "h_mean", "h_max32", "h_argmax_pos", "h_argmax_type",
    "h_argmax_src", "cat_cnt", "cat_frac", "cat_cnt16", "cat_wcnt", "cat_first",
    "h_max_samecat", *(f"cat_cnt_t{i}" for i in range(1, 11)),
    *(f"h_cnt_t{i}" for i in range(1, 11)), *(f"h_max_t{i}" for i in range(1, 11)),
    *(f"h_max_s{i}" for i in range(6)), "h_n06", "h_n08", "h_n09",
))
SAFE_TABULAR_COLUMNS = (
    V1_COLUMNS | frozenset(COLLAB_COLUMNS) | frozenset(GD1_COLUMNS) | frozenset(SID1_COLUMNS) | frozenset(FLOATS)
)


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
    tabular: np.ndarray | None = None  # [C, T], ordered by configured feature names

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


def validate_tabular_config(data_cfg: dict, tabular_columns: list[str], split: str = "train") -> None:
    """Validate model inputs and the train-only temporal holdout before loading any shard."""
    columns = list(tabular_columns)
    if len(columns) != len(set(columns)):
        raise ValueError("duplicate tabular columns")
    for column in columns:
        base = column.removesuffix("_dm").removesuffix("_rk")
        if base not in SAFE_TABULAR_COLUMNS:
            raise ValueError(f"unsupported tabular feature: {column}")
    if any(c.removesuffix("_dm").removesuffix("_rk").startswith("it_") for c in columns):
        if not data_cfg.get("item_stats") or not data_cfg.get("item_stats_until"):
            raise ValueError("item statistics require data.item_stats and data.item_stats_until")
        until = data_cfg["item_stats_until"]
        if split == "train" and (not data_cfg.get("train_from") or data_cfg["train_from"] < until):
            raise ValueError(f"item stats until {until} require train_from >= {until}")
    versions = data_cfg.get("extra_feature_versions") or []
    covis_cutoffs = {version: covis_train_from(version) for version in versions}
    gd1_cutoffs = {version: gd1_train_from(version) for version in versions}
    sid_cutoffs = {version: sid_train_from(version) for version in versions}
    cutoffs = {version: covis_cutoffs[version] or gd1_cutoffs[version] or sid_cutoffs[version] for version in versions}
    if any(c.removesuffix("_dm").removesuffix("_rk").startswith("cf_") for c in columns):
        if not any(covis_cutoffs.values()):
            raise ValueError("co-visitation features require a train cache manifest with train_from")
    if any(c.startswith("gd1_") for c in columns):
        if not any(gd1_cutoffs.values()):
            raise ValueError("gd1 features require a train cache manifest with kind='gd1' and train_from")
    if any(c.startswith(("sid_", "iqp_")) for c in columns):
        if not any(sid_cutoffs.values()):
            raise ValueError("sid1 features require a train cache manifest with kind='sid1' and train_from")
    if split == "train":
        for version, first in cutoffs.items():
            if first and (not data_cfg.get("train_from") or data_cfg["train_from"] < first):
                raise ValueError(f"{version} requires train_from >= {first}")


@lru_cache(maxsize=1)
def _read_item_stats(path: Path, columns: tuple[str, ...], fingerprint: tuple[int, int, int]) -> pl.DataFrame:
    """Keep one projection per worker; a replaced parquet invalidates the cached projection."""
    stats = pl.read_parquet(path, columns=["item_id", *columns])
    if stats["item_id"].is_duplicated().any():
        raise ValueError("duplicate item statistics keys")
    return stats


def _deduplicate_cache(cache: pl.DataFrame, folder: Path) -> pl.DataFrame:
    """Candidate caches mirror raw feeds; the same item can be shown twice. Exact duplicate
    rows are harmless for a key join, but rows with the same key and different features are
    a cache bug. Returns the cache with exact duplicates collapsed."""
    key = pl.struct("feed_id", "item_id")
    if not cache.select(key.is_duplicated().any()).item():
        return cache
    deduplicated = cache.unique(subset=["feed_id", "item_id"], keep="first", maintain_order=True)
    if cache.unique(maintain_order=True).height != deduplicated.height:
        raise ValueError(f"{folder}: duplicate candidate keys with different features")
    return deduplicated


def _hybrid_features(paths: list[Path], feeds: pl.DataFrame, split: str,
                     data_cfg: dict, columns: list[str]) -> np.ndarray:
    validate_tabular_config(data_cfg, columns, split)
    keys = feeds.select("feed_id", "item_id").explode("item_id")
    if keys.select(pl.struct("feed_id", "item_id").is_duplicated().any()).item():
        raise ValueError("raw candidate keys are not unique")
    frame = keys.with_row_index("_row")
    bases = {c.removesuffix("_dm").removesuffix("_rk") for c in columns}
    stats_columns = sorted(c for c in bases if c.startswith("it_"))
    cached_columns = bases - set(stats_columns)
    folders = [(data_cfg.get("feature_version", "v1"), False)]
    folders.extend((version, True) for version in data_cfg.get("extra_feature_versions") or [])
    # Feature caches are numbered by the position of the raw shard in the split (0000.parquet),
    # not by the raw file name (part-00000-....parquet): map the requested paths first.
    shard_index = {str(Path(p).resolve()): i for i, p in enumerate(impression_files(split))}
    if cached_columns:
        for version, is_extra in folders:
            # Co-visitation, gd1 and sid1 columns must come from versions whose train manifests were checked.
            is_covis = is_extra and bool(covis_train_from(version))
            is_gd1 = is_extra and bool(gd1_train_from(version))
            is_sid1 = is_extra and bool(sid_train_from(version))
            wanted = {
                c for c in cached_columns
                if (c.startswith("cf_") == is_covis)
                and (c.startswith("gd1_") == is_gd1)
                and (c.startswith(("sid_", "iqp_")) == is_sid1)
            }
            if not wanted:
                continue
            folder = feature_dir(version, split)
            parts = []
            for path in paths:
                # Canonical caches are numbered by the shard position (0000.parquet); a cache
                # named after the raw file is accepted for legacy/test layouts.
                cache_path = folder / path.name
                if not cache_path.exists():
                    index = shard_index.get(str(Path(path).resolve()))
                    if index is None:
                        raise FileNotFoundError(f"{path}: raw shard is not in {split}")
                    cache_path = folder / f"{index:04d}.parquet"
                if not cache_path.exists():
                    raise FileNotFoundError(f"{cache_path}: missing candidate feature cache")
                schema = pl.read_parquet_schema(cache_path)
                available = sorted(wanted.intersection(schema))
                parts.append(pl.read_parquet(cache_path, columns=["feed_id", "item_id", *available]))
            cache = pl.concat(parts)
            cache = _deduplicate_cache(cache, folder)
            available = [c for c in cache.columns if c not in ("feed_id", "item_id")]
            if not available:
                continue
            # Marker distinguishes a missing row from a legitimate null feature.
            cache = cache.with_columns(pl.lit(True).alias("_matched"))
            frame = frame.join(cache, on=["feed_id", "item_id"], how="left", maintain_order="left",
                               validate="1:1")
            if frame["_matched"].null_count():
                raise ValueError(f"{folder}: candidate key missing from feature cache")
            frame = frame.drop("_matched")
            cached_columns -= set(available)
            if not cached_columns:
                break
    if cached_columns:
        raise ValueError(f"missing cached feature columns: {sorted(cached_columns)}")
    if stats_columns:
        until = data_cfg["item_stats_until"]
        aged = data_cfg.get("eval_item_stats_until")
        path = (item_stats_path("until", until) if split == "train" else
                item_stats_path("until", aged) if aged else item_stats_path("full"))
        stat = path.stat()
        stats = _read_item_stats(path, tuple(stats_columns), (stat.st_ino, stat.st_size, stat.st_mtime_ns))
        frame = frame.join(stats, on="item_id", how="left", maintain_order="left", validate="m:1")
    for column in columns:
        if column.endswith(("_dm", "_rk")):
            base = column[:-3]
            size = pl.len().over("feed_id")
            expr = (pl.col(base) - pl.col(base).mean().over("feed_id") if column.endswith("_dm") else
                    pl.col(base).rank("average").over("feed_id") / size)
            frame = frame.with_columns(expr.alias(column))
    frame = frame.sort("_row")
    return frame.select(pl.col(columns).cast(pl.Float32)).to_numpy().astype(np.float32, copy=False)


def read_feeds(paths: list[Path], split: str, train_cap_t1: int | None = None,
               data_cfg: dict | None = None, tabular_columns: list[str] | None = None) -> FeedBlock:
    has_target = split != "test"
    columns = ["feed_id", "user_embedding", *CANDIDATE, *HISTORY] + (["target"] if has_target else [])
    data_cfg = data_cfg or {}
    dates = _date_filter(data_cfg) if split == "train" else None
    if dates is not None:
        columns.append("timestamp")
    feeds = pl.concat([pl.read_parquet(p, columns=columns) for p in paths])
    if dates is not None:
        feeds = feeds.filter(dates)
    tabular = _hybrid_features(paths, feeds, split, data_cfg, tabular_columns) if tabular_columns else None
    if train_cap_t1 is not None and train_cap_t1 < 0:
        raise ValueError("train_cap_t1 must be nonnegative")
    if split == "train" and train_cap_t1 is not None:
        types = feeds["history__event_type"].to_list()
        keep = []
        for row in types:
            seen = 0
            selected = []
            for index, event_type in enumerate(row):
                seen += event_type == 1
                if event_type != 1 or seen <= train_cap_t1:
                    selected.append(index)
            keep.append(selected)
        for name in HISTORY:
            rows = feeds[name].to_list()
            feeds = feeds.with_columns(pl.Series(name, [[row[i] for i in idx] for row, idx in zip(rows, keep)],
                                                dtype=feeds.schema[name]))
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
        tabular=tabular,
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
    if block.tabular is not None:
        out["tabular"] = np.zeros((b, n, block.tabular.shape[1]), np.float32)
    out["user"] = block.user[feeds]  # int8; user rows are never missing (zeros at worst)
    for i, (k, rows) in enumerate(zip(feeds, picked)):
        m = len(rows)
        out["floats"][i, :m] = block.floats[rows]
        if block.tabular is not None:
            out["tabular"][i, :m] = block.tabular[rows]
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



def feed_batches(block: FeedBlock, order: np.ndarray, batch_feeds: int,
                 attention_budget: int | None = None):
    """Yield full-feed batches whose padded attention matrix fits the configured budget."""
    if batch_feeds < 1 or (attention_budget is not None and attention_budget < 1):
        raise ValueError("batch_feeds and attention_budget must be positive")
    batch = []
    max_c = max_h = 0
    for feed in order:
        c = int(block.c_off[feed + 1] - block.c_off[feed])
        h = int(block.h_off[feed + 1] - block.h_off[feed])
        next_c, next_h = max(max_c, c), max(max_h, h)
        too_large = attention_budget is not None and (len(batch) + 1) * (1 + next_c + next_h) ** 2 > attention_budget
        if batch and (len(batch) == batch_feeds or too_large):
            yield np.asarray(batch, dtype=np.int64)
            batch, max_c, max_h = [], 0, 0
        batch.append(feed)
        max_c, max_h = max(max_c, c), max(max_h, h)
    if batch:
        yield np.asarray(batch, dtype=np.int64)
