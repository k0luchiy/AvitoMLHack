"""Load cached per-candidate features into a training/eval table.

Order of operations per shard: read cache (+ extra feature versions joined by key) -> train
date window (whole feeds) -> item stats and stacked scores join -> in-feed context features (on the FULL feed) -> optional negative sampling
(train only). Sampling after context features keeps ranks/means identical to what
val/test see; stats are joined first so they can be context columns too.

`lean=True` (train) builds the float32 matrix shard by shard and keeps only keys and labels
in the frame, so the full feature frame and the matrix never coexist (peak memory).
"""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import json

import numpy as np
import polars as pl

from ..core.paths import feature_dir, run_dir
from .context import add_context, add_context_gaps
from .covis import covis_train_from
from .gd1 import gd1_train_from
from .item_stats import item_stats_table, msk_timestamp
from .sid import sid_train_from
from .user_cat_stats import user_cat_stats_table

KEYS = ["feed_id", "timestamp", "user_id", "item_id"]
LABELS = ["target", "pos"]
# Never model inputs: IDs (in train the item_id rank inside a feed correlates with
# the shown position, a train-only artifact), labels and timestamps.
NON_FEATURES = set(KEYS + LABELS + ["item_id__embedding_idx"])
COUNT_RATIO_COLUMNS = [*(f"h_cnt_t{t}" for t in range(1, 11)), "h_n06", "h_n08", "h_n09",
                       "u_n", "s1_cnt16", "s1_cnt64", "cat_cnt16"]


@dataclass
class Table:
    frame: pl.DataFrame
    features: list[str]
    matrix: np.ndarray | None = None  # prebuilt X (lean load); feature columns are then not in `frame`

    @property
    def X(self) -> np.ndarray:
        """Float32 matrix built in a single allocation (no extra copy: train X is several GB)."""
        if self.matrix is not None:
            return self.matrix
        return self.frame.select(pl.col(self.features).cast(pl.Float32)).to_numpy().astype(np.float32, copy=False)

    @property
    def y(self) -> np.ndarray | None:
        return self.frame["target"].to_numpy() if "target" in self.frame.columns else None

    @property
    def feed(self) -> np.ndarray:
        return self.frame["feed_id"].to_numpy()

    @property
    def groups(self) -> np.ndarray:
        # Polars len() is unsigned; NumPy 2 refuses uint64 -> int64 in np.repeat (CatBoost).
        return self.frame.group_by("feed_id", maintain_order=True).len()["len"].to_numpy().astype(np.int64, copy=False)

    @property
    def keys(self) -> pl.DataFrame:
        return self.frame.select("feed_id", "item_id")


def add_count_ratios(frame: pl.DataFrame) -> pl.DataFrame:
    """History counts normalized by the number of history events (0 when the history is empty)."""
    if "hist_len" not in frame.columns:
        raise ValueError("count_ratios needs the hist_len column from the history feature cache")
    denominator = pl.col("hist_len").clip(1, None)
    expressions = [
        (pl.col(c) / denominator).cast(pl.Float32).alias(f"{c}_frac")
        for c in COUNT_RATIO_COLUMNS
        if c in frame.columns
    ]
    return frame.with_columns(expressions)


def _date_filter(data_cfg) -> pl.Expr | None:
    """Train feeds in [train_from, train_until) by MSK date; None = no restriction."""
    conditions = []
    if data_cfg.get("train_from"):
        conditions.append(pl.col("timestamp") >= msk_timestamp(data_cfg["train_from"]))
    if data_cfg.get("train_until"):
        conditions.append(pl.col("timestamp") < msk_timestamp(data_cfg["train_until"]))
    return pl.all_horizontal(conditions) if conditions else None


def stacked_scores(split: str, experiments: list[str]) -> pl.DataFrame | None:
    """Scores of earlier experiments as features (`data.stack_from`), column stack__<id>.
    Val: the run's val_pred.parquet (out-of-fold for CV runs); test: test_pred.parquet written by
    tools/predict.py. Train has no honest scores of a model trained on it, so stacking is val/test only."""
    if not experiments:
        return None
    if split == "train":
        raise ValueError("data.stack_from: no out-of-sample scores for train; use it with cv (with_train=False)")
    frame = None
    for exp_id in experiments:
        path = run_dir(exp_id) / f"{split}_pred.parquet"
        if not path.exists():
            raise FileNotFoundError(f"{path}: run tools/train.py / tools/predict.py for {exp_id} first")
        scores = pl.read_parquet(path).select("feed_id", "item_id", pl.col("score").cast(pl.Float32).alias(f"stack__{exp_id}"))
        frame = scores if frame is None else frame.join(scores, on=["feed_id", "item_id"], how="full", coalesce=True)
    return frame


def _join_extra_versions(frame: pl.DataFrame, path, extra_dirs: list) -> pl.DataFrame:
    """Columns of extra feature versions (caches built with only new blocks, same raw shards),
    joined by (feed_id, item_id); columns already present are taken from the main version."""
    for folder in extra_dirs:
        extra_path = folder / path.name
        if not extra_path.exists():
            raise FileNotFoundError(f"{extra_path}: build that feature version for this split (tools/build_features.py)")
        extra = pl.read_parquet(extra_path)
        if extra.height != frame.height:
            raise ValueError(f"{extra_path}: {extra.height} rows, main cache has {frame.height}")
        new = [c for c in extra.columns if c not in frame.columns]
        keys = ["feed_id", "item_id"]
        # Caches for the same split are built from the same raw shards in the same order.
        # A key join can multiply rows when a cache has duplicate candidate pairs, so use a
        # positional hstack once the keys are verified; otherwise keep the safe key join.
        if frame.select(keys).equals(extra.select(keys)):
            frame = frame.hstack(extra.select(new))
        else:
            frame = frame.join(extra.select(*keys, *new), on=keys, how="left", maintain_order="left")
    return frame


def _load_shard(path, data_cfg, stats: pl.DataFrame | None, neg_per_feed: int, seed: int,
                dates: pl.Expr | None = None, stacked: pl.DataFrame | None = None,
                extra_dirs: list | None = None, user_cat: pl.DataFrame | None = None,
                neg_large: int = 0, large_threshold: int = 0) -> pl.DataFrame:
    frame = pl.read_parquet(path)
    if extra_dirs:
        frame = _join_extra_versions(frame, path, extra_dirs)
    if dates is not None:
        frame = frame.filter(dates)
    if stats is not None:
        frame = frame.join(stats, on="item_id", how="left", maintain_order="left").with_columns(
            pl.col("it_n", "it_pos").fill_null(0.0))  # unseen in the window = zero impressions
    if user_cat is not None:  # H-012; unknown user (0) or unseen pair -> nulls
        frame = frame.join(user_cat, on=["user_id", "category_id"], how="left", maintain_order="left")
    if stacked is not None:
        frame = frame.join(stacked, on=["feed_id", "item_id"], how="left", maintain_order="left")
    if data_cfg.get("count_ratios", False):
        frame = add_count_ratios(frame)
    if data_cfg.get("context", True):
        frame = add_context(frame, data_cfg.get("context_columns"))
    gap_columns = data_cfg.get("context_gap_columns") or []
    if gap_columns:
        # H-059: only over the full feed, before negatives are sampled.
        frame = add_context_gaps(frame, list(gap_columns), data_cfg.get("context_gap_scope", "category"))
    if neg_per_feed:
        noise = pl.Series("_r", np.random.default_rng(seed).random(len(frame)), dtype=pl.Float32)
        viewed = data_cfg.get("neg_viewed_margin")
        n_hard = data_cfg.get("neg_hard_per_feed") or 0
        if n_hard and viewed is not None:
            raise ValueError("data.neg_hard_per_feed and data.neg_viewed_margin are exclusive")
        if n_hard:
            frame = frame.with_columns(noise).filter(_hard_negative_keep(n_hard, neg_per_feed, data_cfg)).drop("_r")
        elif viewed is None:
            budget = pl.lit(neg_per_feed)
            if neg_large and large_threshold:
                budget = pl.when(pl.len().over("feed_id") > large_threshold).then(pl.lit(neg_large)) \
                    .otherwise(pl.lit(neg_per_feed))
            frame = frame.with_columns(noise).filter(
                (pl.col("target") == 1) | (pl.col("_r").rank("ordinal").over(["feed_id", "target"]) <= budget)
            ).drop("_r")
        else:
            # Negatives only from the part of the feed the user likely saw: shown position (train `pos`)
            # at most `viewed` below the last click. `pos` only selects rows, it is not a feature.
            # The flag is a column (computed per feed, not inside the per-(feed, target) rank window) and
            # a single filter keeps the peak memory of the parallel shard load; ineligible rows rank after
            # all noise values in [0, 1).
            last_click = pl.when(pl.col("target") == 1).then(pl.col("pos")).max().over("feed_id")
            frame = frame.with_columns(noise, (pl.col("pos") <= last_click + viewed).fill_null(False).alias("_v"))
            rank = pl.when(pl.col("_v")).then(pl.col("_r")).otherwise(2.0).rank("ordinal").over(["feed_id", "target"])
            frame = frame.filter((pl.col("target") == 1) | (pl.col("_v") & (rank <= neg_per_feed))).drop("_r", "_v")
    return frame


def _hard_negative_keep(n_hard: int, neg_per_feed: int, data_cfg) -> pl.Expr:
    """H-016: all positives + up to `n_hard` hardest negatives + random negatives up to `neg_per_feed`.

    Hardness = mean of the in-feed percentile ranks (context `<col>_rk`, full feed) of
    `data.neg_hard_columns` — no label and no model score. Ties are broken by the shard's
    noise column `_r` (seeded). Negatives without any hardness value are never "hard"; when a feed
    has fewer hard candidates, the random part fills up to the same total limit."""
    columns = [f"{c}_rk" for c in data_cfg.get("neg_hard_columns") or ["h_max", "cos"]]
    neg = pl.col("target") == 0
    hardness = pl.mean_horizontal(columns)  # nulls ignored; null when all are null
    key = pl.when(neg & hardness.is_not_null()).then(-hardness.cast(pl.Float64) + pl.col("_r").cast(pl.Float64) * 1e-7)
    hard = neg & (key.rank("ordinal").over("feed_id") <= n_hard).fill_null(False)
    n_taken = hard.cast(pl.Int32).sum().over("feed_id")
    rest = pl.when(neg & ~hard).then(pl.col("_r")).otherwise(2.0).rank("ordinal").over("feed_id")
    return (pl.col("target") == 1) | hard | (neg & ~hard & (rest <= neg_per_feed - n_taken))


def pos_inference_values(data_cfg) -> list[int]:
    """`data.pos_inference_value`: one constant or a list (H-007: scores averaged over these positions)."""
    value = data_cfg.get("pos_inference_value", 0)
    return [int(v) for v in value] if isinstance(value, (list, tuple)) else [int(value)]


def pos_averaged(predict, features: list[str], data_cfg):
    """Wrap `predict(X)` for val/test of a `pos_feature` model: with several `pos_inference_value`s the
    score is the mean over them (marginalising the shown position, which is random in val/test).
    The `pos` column of X is overwritten in place and left at the first value; X is never copied."""
    values = pos_inference_values(data_cfg)
    if not data_cfg.get("pos_feature", False) or len(values) == 1:
        return predict
    column = features.index("pos")

    def averaged(X):
        if not X.flags.writeable:
            X = X.copy()
        total = None
        for value in values:
            X[:, column] = value
            pred = np.asarray(predict(X), dtype=np.float64)
            total = pred if total is None else total + pred
        X[:, column] = values[0]
        return total / len(values)

    return averaged


def _features(columns: list[str], data_cfg: dict) -> list[str]:
    excluded = set(NON_FEATURES)
    if data_cfg.get("pos_feature", False):
        excluded.discard("pos")
    drop = set(data_cfg.get("drop_features", []))
    return sorted(c for c in columns if c not in excluded and c not in drop)


def _lean(parts: list[pl.DataFrame], features: list[str], keep_columns: tuple[str, ...] = ()) -> tuple[pl.DataFrame, np.ndarray]:
    """Same rows and order as concat(parts).sort("feed_id", maintain_order=True), but the matrix
    is filled shard by shard and each shard's feature columns are released right after.
    `keep_columns` are feature columns that the frame must also keep (e.g. `category_id` for
    pair construction), even though they stay in the matrix."""
    missing = set(keep_columns) - set(parts[0].columns)
    if missing:
        raise ValueError(f"lean load: keep_columns missing from the cache: {sorted(missing)}")
    feed = np.concatenate([part["feed_id"].to_numpy() for part in parts])
    order = np.argsort(feed, kind="stable")
    target_row = np.empty_like(order)
    target_row[order] = np.arange(len(order))
    matrix = np.empty((len(feed), len(features)), np.float32)
    keep = [c for c in parts[0].columns if c not in features or c in KEYS + LABELS or c in keep_columns]
    offset = 0
    for i, part in enumerate(parts):
        n = part.height
        matrix[target_row[offset:offset + n]] = part.select(pl.col(features).cast(pl.Float32)).to_numpy()
        parts[i] = part.select(keep)
        offset += n
    frame = pl.concat(parts, how="diagonal_relaxed").sort("feed_id", maintain_order=True)
    return frame, matrix


def load_table(split: str, data_cfg: dict, seed: int = 0, threads: int = 6, lean: bool = False,
               keep_columns: tuple[str, ...] = ()) -> Table:
    is_train = split == "train"
    stacked = stacked_scores(split, list(data_cfg.get("stack_from") or []))
    folder = feature_dir(data_cfg["feature_version"], split)
    files = sorted(folder.glob("*.parquet"))
    if is_train and data_cfg.get("train_files"):
        files = files[: data_cfg["train_files"]]
    if not files:
        raise FileNotFoundError(f"No cached features in {folder}: run tools/build_features.py")
    extra_dirs = [feature_dir(v, split) for v in data_cfg.get("extra_feature_versions") or []]
    if is_train:
        for version in data_cfg.get("extra_feature_versions") or []:
            covis_first = covis_train_from(version)
            gd1_first = gd1_train_from(version)
            sid_first = sid_train_from(version)
            first = covis_first or gd1_first or sid_first
            kind = "co-visitation" if covis_first else ("gd1" if gd1_first else "sid1")
            if first is None:
                manifest_path = feature_dir(version, "train") / "_manifest.json"
                if manifest_path.exists():
                    manifest = json.loads(manifest_path.read_text())
                    if manifest.get("kind") == "seq":
                        first = manifest.get("train_from")
                        kind = "sequential features"
                    elif manifest.get("kind") == "itd1":
                        first = manifest.get("train_from")
                        kind = "item dynamics features"
            if first and (not data_cfg.get("train_from") or data_cfg["train_from"] < first):
                raise ValueError(f"{version}: {kind} for train rows only from {first} "
                                 f"(data.train_from={data_cfg.get('train_from')}); earlier rows are NaN")

    stats = None
    if data_cfg.get("item_stats"):
        until = data_cfg["item_stats_until"]
        if is_train and (not data_cfg.get("train_from") or data_cfg["train_from"] < until):
            raise ValueError(f"item stats until {until}: train rows must start at or after it "
                             f"(data.train_from={data_cfg.get('train_from')}), else they see their own labels")
        aged = data_cfg.get("eval_item_stats_until")  # H-025: val/test stats as stale as test's
        stats = item_stats_table("until", until) if is_train else (
            item_stats_table("until", aged) if aged else item_stats_table("full", until))

    user_cat = None
    if data_cfg.get("user_cat_stats"):
        until = data_cfg.get("user_cat_stats_until") or data_cfg["item_stats_until"]
        if is_train and (not data_cfg.get("train_from") or data_cfg["train_from"] < until):
            raise ValueError(f"user x category stats until {until}: train rows must start at or after it "
                             f"(data.train_from={data_cfg.get('train_from')}), else they see their own labels")
        user_cat = user_cat_stats_table("until" if is_train else "full", until)
        # once per load: key dtypes of the cache, and only the users of these shards (the table has ~3e7 rows)
        schema = pl.read_parquet_schema(files[0])
        users = pl.scan_parquet(files).select(pl.col("user_id").unique()).collect()
        user_cat = user_cat.with_columns(pl.col("user_id").cast(schema["user_id"]),
                                         pl.col("category_id").cast(schema["category_id"])) \
            .join(users, on="user_id", how="semi")

    neg = data_cfg.get("neg_per_feed", 0) if is_train else 0
    dates = _date_filter(data_cfg) if is_train else None
    with ThreadPoolExecutor(data_cfg.get("load_threads") or threads) as pool:  # fewer = lower peak memory, same rows
        parts = list(pool.map(
            lambda a: _load_shard(a[1], data_cfg, stats, neg, seed + a[0], dates, stacked, extra_dirs, user_cat,
                                  int(data_cfg.get("neg_per_feed_large") or 0),
                                  int(data_cfg.get("large_feed_threshold") or 0)),
            enumerate(files)))

    if not is_train and data_cfg.get("pos_feature", False):
        # Position debiasing: train learns the effect of the shown position from real `pos`;
        # val/test never read `pos` (it is not there) and all candidates get one constant,
        # so the ranking reflects relevance "as if shown at that position".
        value = pos_inference_values(data_cfg)[0]  # a list is averaged over by `pos_averaged`
        parts = [part.with_columns(pl.lit(value, dtype=pl.Int16).alias("pos")) for part in parts]
    columns = list(dict.fromkeys(c for part in parts for c in part.columns))
    features = _features(columns, data_cfg)
    if lean:
        # Shards built by different builder versions may order columns differently: only the set matters,
        # columns are selected by name.
        if any(set(part.columns) != set(parts[0].columns) for part in parts):
            raise ValueError("lean load needs the same columns in every shard")
        frame, matrix = _lean(parts, features, keep_columns)
        return Table(frame, features, matrix)
    frame = pl.concat(parts, how="diagonal_relaxed").sort("feed_id", maintain_order=True)  # align by name
    return Table(frame, features)
