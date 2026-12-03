"""H-091 train-only matched exposures and an auxiliary ranking loss."""

from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import polars as pl
import torch
from loguru import logger
from torch.nn import functional as F
from torch.utils.data import IterableDataset, get_worker_info

from ..features.tabular import _date_filter
from ..nn.data import CANDIDATE, HISTORY, _build_block, collate

MATCH = ["day", "position_bin", "size_bin", "category_id"]
# Competition timestamps are UTC seconds. Europe/Moscow is UTC+03 during the data windows.
MOSCOW_OFFSET = 3 * 60 * 60


def _train_scan(paths, data_cfg):
    scan = pl.scan_parquet(paths)
    dates = _date_filter(data_cfg)
    return scan if dates is None else scan.filter(dates)


def _exposures(paths, data_cfg, auxiliary):
    scan = _train_scan(paths, data_cfg)
    size = pl.col("item_id").list.len()
    size_bin = sum((size > limit).cast(pl.Int8) for limit in auxiliary["feed_size_upper_bounds"])
    return (
        scan.select(
            "feed_id", "user_id", "item_id", "category_id", "target",
            pl.int_ranges(0, size, dtype=pl.UInt16).alias("candidate"),
            ((pl.col("timestamp").cast(pl.Int64) + MOSCOW_OFFSET) // 86_400).alias("day"),
            size_bin.alias("size_bin"),
            pl.col("pos").list.eval(pl.element() // auxiliary["position_bin_width"]).alias("position_bin"),
        )
        .explode("item_id", "category_id", "target", "candidate", "position_bin")
        .filter(
            (pl.col("user_id") > 0) & (pl.col("item_id") > 0)
            & pl.col("target").is_in([0, 1]) & (pl.col("position_bin") >= 0)
        )
        .drop_nulls("category_id")
        .collect(engine="streaming")
    )


def _popularity(paths, data_cfg, base):
    return (
        _train_scan(paths, data_cfg).select("item_id").explode("item_id")
        .filter(pl.col("item_id") > 0).group_by("item_id").len()
        .with_columns(pl.col("len").log(base).floor().cast(pl.UInt8).alias("popularity"))
        .select("item_id", "popularity").collect(engine="streaming")
    )


def _choose_negatives(positives, negatives, keys):
    """First eligible negative in seeded order, without materializing a Cartesian join."""
    group_keys = negatives.select(keys).unique().with_row_index("group")
    groups = positives.with_row_index("positive").join(group_keys, on=keys)
    groups_neg = negatives.join(group_keys, on=keys).sort("group", "order", "feed_id", "candidate")
    group = groups["group"].to_numpy()
    pos_idx = groups["positive"].to_numpy().astype(np.int64)
    counts = np.bincount(groups_neg["group"].to_numpy().astype(np.int64), minlength=len(group_keys))
    bounds = np.r_[0, counts.cumsum()]
    cursor = bounds[group].copy()
    limits = bounds[group + 1]
    reference = groups_neg.select("user_id", "feed_id").to_numpy()
    queries = positives.select("user_id", "feed_id").to_numpy()
    found = np.full(len(positives), -1, dtype=np.int64)
    while len(cursor):
        match = (queries[pos_idx] != reference[cursor]).all(axis=1)
        found[pos_idx[match]] = cursor[match]
        remaining = ~match & (cursor + 1 < limits)
        cursor, limits, pos_idx = cursor[remaining] + 1, limits[remaining], pos_idx[remaining]
    return found, groups_neg.select("feed_id", "candidate", "user_id").to_numpy()


def _control_permutation(anchors, negatives, strata):
    """Swap true negatives only when both swapped pairs are eligible."""
    pending = defaultdict(list)
    permutation = np.full(len(anchors), -1, dtype=np.int64)
    for current, stratum in enumerate(strata):
        candidates = pending[stratum]
        feed, _, user, item = anchors[current]
        neg_feed, _, neg_user = negatives[current]
        for slot, previous in enumerate(candidates):
            prev_feed, _, prev_user, prev_item = anchors[previous]
            prev_neg_feed, _, prev_neg_user = negatives[previous]
            if (item != prev_item and user != prev_neg_user and prev_user != neg_user
                    and feed != prev_neg_feed and prev_feed != neg_feed):
                permutation[current], permutation[previous] = previous, current
                candidates.pop(slot)
                break
        else:
            candidates.append(current)
    return permutation


def matched_exposures(rows, popularity, seed, cap, item_counts):
    """Triples [positive, same-item negative, swapped negative] for both arms."""
    rows = rows.join(popularity, on="item_id", validate="m:1").with_columns(
        pl.struct("feed_id", "candidate").hash(seed=seed).alias("order")
    )
    positives = rows.filter(pl.col("target") == 1).sort("order", "feed_id", "candidate")
    negatives = rows.filter(pl.col("target") == 0)
    same_ids, same = _choose_negatives(positives, negatives, [*MATCH, "item_id"])
    candidates = []
    local_counts = Counter()
    items = positives["item_id"].to_numpy()
    for index in np.flatnonzero(same_ids >= 0):
        item = int(items[index])
        if item_counts[item] + local_counts[item] < cap:
            local_counts[item] += 1
            candidates.append(index)
    candidates = np.asarray(candidates, dtype=np.int64)
    positives = positives[candidates]
    anchors = positives.select("feed_id", "candidate", "user_id", "item_id").to_numpy()
    negatives = same[same_ids[candidates]]
    strata = positives.select(*MATCH, "popularity").iter_rows()
    permutation = _control_permutation(anchors, negatives, strata)
    keep = np.flatnonzero(permutation >= 0)
    item_counts.update(int(item) for item in anchors[keep, 3])
    return np.stack([anchors[keep, :2], negatives[keep, :2], negatives[permutation[keep], :2]], axis=1)


def _make_batch(block, triples, negative):
    feed_selection, batch_rows = np.unique(triples[:, :, 0], return_inverse=True)
    # Avoid relying on NumPy's version-dependent shape of return_inverse.
    batch_rows = batch_rows.reshape(triples.shape[:2])
    batch = collate(block, feed_selection)
    batch["pair_indices"] = np.column_stack(
        [batch_rows[:, 0], triples[:, 0, 1], batch_rows[:, negative], triples[:, negative, 1]]
    ).astype(np.int64)
    return batch


class SameItemTrainFeeds(IterableDataset):
    """Keep all three exposures together and use identical batches in both arms.

    A deterministic train-shard partition keeps matching and embedding joins bounded.
    Compact pair plans are retained across epochs, one pool of full feeds is read at a time.
    """

    def __init__(self, files, batch_feeds, seed, *, auxiliary, train_cap_t1=None,
                 data_cfg=None, tabular_columns=None, attention_budget=None):
        self.data_cfg = dict(data_cfg or {})
        self.auxiliary = dict(auxiliary)
        self.files = [Path(path) for path in files]
        self.train_cap_t1, self.tabular_columns = train_cap_t1, tabular_columns
        if self.data_cfg.get("train_windows") or self.data_cfg.get("train_from") != self.auxiliary["train_from"]:
            raise ValueError("same_item_pairwise requires one train window matching auxiliary.train_from")
        if self.auxiliary["timezone"] != "Europe/Moscow" or self.auxiliary["score_normalization"] != "feed_zscore":
            raise ValueError("same_item_pairwise requires MSK dates and feed_zscore")
        if self.auxiliary["max_pairs_per_positive"] != 1:
            raise ValueError("same_item_pairwise selects one pair per eligible positive")
        if batch_feeds < 3:
            raise ValueError("same_item_pairwise requires a batch budget of at least three feeds")
        if self.auxiliary["position_bin_width"] < 1 or self.auxiliary["max_pairs_per_item"] < 1:
            raise ValueError("same_item_pairwise requires positive width and item cap")
        if self.auxiliary["popularity_bucket_base"] <= 1 or self.auxiliary.get("shards_per_pool", 64) < 1:
            raise ValueError("same_item_pairwise requires popularity base > 1 and nonempty pools")
        self.negative = {"same_item": 1, "shuffled_item": 2}.get(self.auxiliary["pair_mode"])
        if self.negative is None:
            raise ValueError("same_item_pairwise requires same_item or shuffled_item mode")
        self.batch_pairs = batch_feeds // 3
        self.attention_budget = attention_budget
        self.seed = seed
        self.plans = None

    def _build_plans(self):
        auxiliary = self.auxiliary
        pair_seed = int(auxiliary["pair_seed"])
        pool_size = int(auxiliary.get("shards_per_pool", 64))
        files = np.random.default_rng(pair_seed).permutation(self.files).tolist()
        popularity = _popularity(files, self.data_cfg, auxiliary["popularity_bucket_base"])
        item_counts = Counter()
        plans = []
        n_pos = 0
        for start in range(0, len(files), pool_size):
            paths = files[start:start + pool_size]
            rows = _exposures(paths, self.data_cfg, auxiliary)
            n_pos += rows["target"].sum()
            triples = matched_exposures(rows, popularity, pair_seed, auxiliary["max_pairs_per_item"], item_counts)
            if len(triples):
                plans.append((paths, triples))
        if not plans:
            raise ValueError("same_item_pairwise: no triples shared by both experimental arms")
        logger.info(
            "H-091 matched {} of {} positive exposures across {} nonempty pools (pool size {}, seed {})",
            sum(len(triples) for _, triples in plans), n_pos, len(plans), pool_size, pair_seed,
        )
        return plans

    def __iter__(self):
        if get_worker_info() is not None:
            raise ValueError("SameItemTrainFeeds requires num_workers=0")
        if self.plans is None:
            self.plans = self._build_plans()
        rng = np.random.default_rng(self.seed)
        columns = ["feed_id", "user_embedding", *CANDIDATE, *HISTORY, "target"]
        while True:
            for index in rng.permutation(len(self.plans)):
                paths, triples = self.plans[index]
                feed_ids, mapped = np.unique(triples[:, :, 0], return_inverse=True)
                feed_dtype = pl.read_parquet_schema(paths[0])["feed_id"]
                feeds = (
                    _train_scan(paths, self.data_cfg)
                    .filter(pl.col("feed_id").is_in(pl.Series(feed_ids, dtype=feed_dtype).implode()))
                    .select(columns).collect(engine="streaming").sort("feed_id")
                )
                if not np.array_equal(feeds["feed_id"].to_numpy(), feed_ids):
                    raise ValueError("same_item_pairwise: an exposure feed is missing or duplicated")
                block = _build_block(feeds, paths, "train", self.data_cfg, self.tabular_columns, self.train_cap_t1)
                del feeds
                triples = triples.copy()
                triples[:, :, 0] = mapped.reshape(triples.shape[:2])
                # Bucket by padded candidate and history lengths of the whole triple.
                rows = triples[:, :, 0]
                candidates = block.sizes[rows].max(axis=1)
                history = np.diff(block.h_off)[rows].max(axis=1)
                order = rng.permutation(len(triples))
                for start in range(0, len(order), self.batch_pairs * 4):
                    pool = order[start:start + self.batch_pairs * 4]
                    sorted_pool = pool[np.lexsort((candidates[pool], history[pool] // 32))]
                    for batch in self._pool_batches(sorted_pool, candidates, history):
                        yield [_make_batch(block, triples[batch], self.negative)]

    def _pool_batches(self, pool, candidates, history):
        start = 0
        max_candidates = max_history = 0
        for index, row in enumerate(pool):
            next_candidates = max(max_candidates, int(candidates[row]))
            next_history = max(max_history, int(history[row]))
            exceeds_budget = (
                self.attention_budget is not None
                and (1 + next_candidates + next_history) ** 2 > self.attention_budget
            )
            if index > start and (index - start == self.batch_pairs or exceeds_budget):
                yield pool[start:index]
                start = index
                next_candidates, next_history = int(candidates[row]), int(history[row])
            max_candidates, max_history = next_candidates, next_history
        yield pool[start:]


def same_item_pairwise_loss(scores, batch, *, std_floor):
    """Pairwise logistic loss on standardized real candidates within each feed."""
    scores = scores.float()
    valid = ~batch["c_pad"]
    if std_floor <= 0:
        raise ValueError("same_item_pairwise requires score_std_floor > 0")
    scores = scores.masked_fill(~valid, 0.0)
    count = valid.sum(dim=1, keepdim=True).clamp_min(1)
    centered = (scores - scores.sum(dim=1, keepdim=True) / count).masked_fill(~valid, 0.0)
    sigma = ((centered.square().sum(dim=1, keepdim=True) / count).clamp_min(std_floor ** 2)).sqrt()
    z = centered / sigma
    pos_feed, pos_candidate, neg_feed, neg_candidate = batch["pair_indices"].T
    delta = z[pos_feed, pos_candidate] - z[neg_feed, neg_candidate]
    return F.softplus(-delta).mean()
