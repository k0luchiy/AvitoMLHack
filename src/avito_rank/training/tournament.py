"""Pairwise tournament reranker for the top-N candidates of a base model (config key
`tournament`, H-066).

The base model orders the whole feed; this module learns `P(A ≻ B | pair, history)` on
train-only positive/negative pairs, then reorders the base's top-N (30 by default) with
Copeland aggregation. The set of candidates is unchanged, so recall@N stays the same.

Pair features are **differences** of scalar candidate features (`f1..f5`, `dot`, `cos`,
`h_*`, `it_*`, `cf_*`, context `_rk`/`_dm`) plus two pair extras: `same_category` and
`cat_share_diff`. Base score/rank are not inputs: the model must add information, not
repeat the base. `target`, `pos`, IDs and `timestamp` are never features.

    tournament = dict(base="E-20261124-blend-top3", top_n=30, neg_per_positive=10,
                      holdout_feeds=0.1, num_boost_round=400, early_stopping=50)
"""
import json
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import polars as pl
from loguru import logger

from ..core.config import Config
from ..core.paths import run_dir
from ..core.registry import HOOKS
from ..features.tabular import load_table
from .runner import Runner, finish, prepare_run

# Scalar columns whose difference is allowed as a pair feature. Context versions
# (`_rk`, `_dm`) are added automatically when the cache has them.
BASE_PAIR_FEATURES = (
    "f1", "f2", "f3", "f4", "f5", "dot", "cos",
    "h_max", "h_max8", "h_top5", "h_centroid", "h_mean",
    "cat_frac", "cat_wcnt", "cc_mean",
    "h_max_t1", "h_max_t2", "h_max_t3",
    "it_n", "it_ctr", "it_pos_mean",
    "cf_sum", "cf_max", "cf_rec", "cf_nh", "cf_own",
    "feed_size",
)
PAIR_EXTRAS = ("same_category", "cat_share_diff")
DEFAULTS = dict(
    base="E-20261124-blend-top3", top_n=30, neg_per_positive=10, holdout_feeds=0.1,
    pair_features=None, num_boost_round=400, early_stopping=50, log_every=50,
    params=dict(objective="binary", learning_rate=0.05, num_leaves=31, min_data_in_leaf=500,
                feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, lambda_l2=10.0,
                max_bin=255, num_threads=14, seed=1),
)


def tournament_config(cfg: Config) -> dict:
    unknown = set(cfg.tournament) - set(DEFAULTS)
    if unknown:
        raise ValueError(f"tournament: unknown keys {sorted(unknown)}")
    params = {**DEFAULTS, **dict(cfg.tournament)}
    params["params"] = {**DEFAULTS["params"], **dict(params.get("params") or {})}
    for key in ("top_n", "neg_per_positive", "num_boost_round"):
        if int(params[key]) < 1:
            raise ValueError(f"tournament.{key} must be positive")
    if not 0.0 < float(params["holdout_feeds"]) < 1.0:
        raise ValueError("tournament.holdout_feeds must be in (0, 1)")
    return params


def pair_feature_names(features: list[str], requested=None) -> list[str]:
    """Difference features for a pair: curated scalar columns and their `_rk`/`_dm` versions."""
    if requested is not None:
        missing = sorted(set(requested) - set(features))
        if missing:
            raise ValueError(f"tournament.pair_features missing from the cache: {missing[:10]}")
        return list(requested)
    selected = []
    for name in features:
        if name == "category_id":
            continue
        base = name[:-3] if name.endswith(("_rk", "_dm")) else name
        if base in BASE_PAIR_FEATURES:
            selected.append(name)
    if not selected:
        raise ValueError("tournament: no pair features found in the table")
    return selected


def _feed_blocks(feed: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    starts = np.r_[0, np.flatnonzero(feed[1:] != feed[:-1]) + 1]
    return starts, np.diff(np.r_[starts, len(feed)])


def _count_pairs(target: np.ndarray, starts: np.ndarray, sizes: np.ndarray, take: int,
                 feeds: set[int] | None, feed: np.ndarray) -> int:
    total = 0
    for start, size in zip(starts, sizes):
        if feeds is not None and int(feed[start]) not in feeds:
            continue
        block = target[start:start + size]
        n_pos = int(block.sum())
        n_neg = size - n_pos
        if n_pos and n_neg:
            total += n_pos * min(n_neg, take)
    return total


def build_pairs(frame: pl.DataFrame, X: np.ndarray, features: list[str], *, pair_features: list[str],
                neg_per_positive: int = 10, seed: int = 42, feeds: set[int] | None = None
                ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Ordered pairs for LightGBM binary: (positive, negative) with label 1 and the reverse
    with label 0. `X` is the lean feature matrix; `frame` keeps `feed_id`, `target`,
    `category_id` and `cat_share_feed` (pass `keep_columns` to the lean loader).

    Returns `(pairs, labels, pair_feed)`, where `pairs` has one column per pair feature plus
    `PAIR_EXTRAS`. Everything is deterministic for a given seed."""
    missing = {"feed_id", "target", "category_id", "cat_share_feed"} - set(frame.columns)
    if missing:
        raise ValueError(f"build_pairs needs columns kept in the frame: {sorted(missing)}")
    feed = frame["feed_id"].to_numpy()
    target = frame["target"].to_numpy()
    category = frame["category_id"].to_numpy()
    cat_share = frame["cat_share_feed"].to_numpy()
    starts, sizes = _feed_blocks(feed)
    total = _count_pairs(target, starts, sizes, neg_per_positive, feeds, feed)
    if total == 0:
        raise ValueError("build_pairs: no positive/negative pairs (check target and neg_per_feed)")
    width = len(pair_features) + len(PAIR_EXTRAS)
    pairs = np.empty((2 * total, width), np.float32)
    labels = np.empty(2 * total, np.float32)
    pair_feed = np.empty(2 * total, np.int64)
    column = {name: k for k, name in enumerate(features)}
    selected = [column[name] for name in pair_features]
    rng = np.random.default_rng(seed)
    row = 0
    for start, size in zip(starts, sizes):
        feed_id = int(feed[start])
        if feeds is not None and feed_id not in feeds:
            continue
        block = target[start:start + size]
        pos = start + np.flatnonzero(block == 1)
        neg = start + np.flatnonzero(block == 0)
        if len(pos) == 0 or len(neg) == 0:
            continue
        take = min(len(neg), neg_per_positive)
        for positive in pos:
            negatives = rng.choice(neg, size=take, replace=False)
            diff = X[np.full(take, positive)][:, selected] - X[negatives][:, selected]
            extras = np.empty((take, len(PAIR_EXTRAS)), np.float32)
            extras[:, 0] = (category[positive] == category[negatives]).astype(np.float32)
            extras[:, 1] = cat_share[positive] - cat_share[negatives]
            half = row + take
            pairs[row:half, :len(selected)] = diff
            pairs[row:half, len(selected):] = extras
            pairs[half:row + 2 * take, :len(selected)] = -diff
            pairs[half:row + 2 * take, len(selected):] = extras * (1.0, -1.0)
            labels[row:half] = 1.0
            labels[half:row + 2 * take] = 0.0
            pair_feed[row:row + 2 * take] = feed_id
            row += 2 * take
    if row != 2 * total:
        raise RuntimeError(f"pair assembly mismatch: wrote {row}, expected {2 * total}")
    return pairs, labels, pair_feed


def _diff(X: np.ndarray, i: np.ndarray, j: np.ndarray, selected: list[int],
          category: np.ndarray, cat_share: np.ndarray) -> np.ndarray:
    width = len(selected) + len(PAIR_EXTRAS)
    out = np.empty((len(i), width), np.float32)
    out[:, :len(selected)] = X[i][:, selected] - X[j][:, selected]
    out[:, len(selected)] = (category[i] == category[j]).astype(np.float32)
    out[:, len(selected) + 1] = cat_share[i] - cat_share[j]
    return out


def rerank(X: np.ndarray, frame: pl.DataFrame, features: list[str], base_score: np.ndarray,
           model: lgb.Booster | None, pair_features: list[str], top_n: int = 30,
           batch_feeds: int = 256) -> np.ndarray:
    """Reorder the base's top-N inside every feed with Copeland aggregation.

    For every unordered pair of finalists `i < j` the model predicts `P(i ≻ j)`; the
    Copeland score of `i` is the sum of its win probabilities. Non-finalists keep their
    base order below all finalists, so only the top-N order changes (H-066)."""
    feed = frame["feed_id"].to_numpy()
    if len(feed) != len(base_score):
        raise ValueError(f"base_score has {len(base_score)} rows, frame has {len(feed)}")
    category = frame["category_id"].to_numpy()
    cat_share = frame["cat_share_feed"].to_numpy()
    starts, sizes = _feed_blocks(feed)
    column = {name: k for k, name in enumerate(features)}
    selected = [column[name] for name in pair_features]
    out = np.empty(len(feed), np.float64)

    for batch_start in range(0, len(starts), batch_feeds):
        batch = range(batch_start, min(batch_start + batch_feeds, len(starts)))
        rows, offsets = [], []
        for b in batch:
            start, size = starts[b], sizes[b]
            order = np.argsort(-base_score[start:start + size], kind="stable")
            top = order[:min(top_n, size)]
            top = np.sort(top)  # canonical order: i < j is also table order
            offsets.append((start, size, top))
            if len(top) > 1:
                iu, ju = np.triu_indices(len(top), 1)
                rows.append((start + top[iu], start + top[ju]))
        if rows:
            i = np.concatenate([r[0] for r in rows])
            j = np.concatenate([r[1] for r in rows])
            diff = _diff(X, i, j, selected, category, cat_share)
            prob = model.predict(diff) if model is not None else np.full(len(i), 0.5)
            cursor = 0
            for start, size, top in offsets:
                n = len(top)
                copeland = np.zeros(n)
                if n > 1:
                    iu, ju = np.triu_indices(n, 1)
                    p = prob[cursor:cursor + len(iu)]
                    np.add.at(copeland, iu, p)
                    np.add.at(copeland, ju, 1.0 - p)
                    cursor += len(iu)
                top_rows = start + top
                rank = np.lexsort((-base_score[top_rows], -copeland))
                ordered = top_rows[rank]
                out[ordered] = (n - 1 - np.arange(n)) / max(n - 1, 1)
                rest = np.setdiff1d(np.arange(start, start + size), top_rows, assume_unique=False)
                if len(rest):
                    rest = rest[np.argsort(-base_score[rest], kind="stable")]
                    out[rest] = -1.0 - np.arange(len(rest)) / len(rest)
    return out


def _base_scores(frame: pl.DataFrame, split: str, base: str) -> np.ndarray:
    path = run_dir(base) / f"{split}_pred.parquet"
    if not path.exists():
        raise FileNotFoundError(f"{path}: run tools/train.py / tools/predict.py for {base} first")
    scores = pl.read_parquet(path, columns=["feed_id", "item_id", "score"])
    joined = frame.select("feed_id", "item_id").join(scores, on=["feed_id", "item_id"], how="left",
                                                     maintain_order="left")
    values = joined["score"].to_numpy()
    if not np.isfinite(values).all():
        raise ValueError(f"{path}: missing or non-finite base scores")
    return values


class _TournamentModel:
    def __init__(self, booster: lgb.Booster, features: list[str], pair_features: list[str],
                 base: str, top_n: int):
        self.booster, self.features = booster, features
        self.pair_features, self.base, self.top_n = pair_features, base, top_n

    def predict(self, X, frame):
        return rerank(X, frame, self.features, _base_scores(frame, "val", self.base), self.booster,
                      self.pair_features, self.top_n)


def train_tournament(cfg: Config) -> dict:
    params = tournament_config(cfg)
    out, sink, seed = prepare_run(cfg)
    started = time.time()
    train = load_table("train", cfg.data, seed=seed, lean=True,
                       keep_columns=["category_id", "cat_share_feed"])
    features = list(train.features)
    pair_features = pair_feature_names(features, params["pair_features"])
    feed = train.frame["feed_id"].to_numpy()
    unique = np.unique(feed)
    holdout_n = max(1, int(round(len(unique) * float(params["holdout_feeds"]))))
    holdout_feeds = set(np.random.default_rng(seed + 1).choice(unique, size=holdout_n, replace=False).tolist())
    train_feeds = set(unique.tolist()) - holdout_feeds
    X = train.X
    Xp, yp, _ = build_pairs(train.frame, X, features, pair_features=pair_features,
                            neg_per_positive=int(params["neg_per_positive"]), seed=seed, feeds=train_feeds)
    Xv, yv, _ = build_pairs(train.frame, X, features, pair_features=pair_features,
                            neg_per_positive=int(params["neg_per_positive"]), seed=seed + 2,
                            feeds=holdout_feeds)
    del train
    logger.info(f"tournament pairs: {len(yp):,} train, {len(yv):,} holdout, "
                f"{len(pair_features) + len(PAIR_EXTRAS)} features, {len(train_feeds):,} feeds")
    dtrain = lgb.Dataset(Xp, label=yp, feature_name=pair_features + list(PAIR_EXTRAS),
                         free_raw_data=True)
    dvalid = lgb.Dataset(Xv, label=yv, reference=dtrain, free_raw_data=True)
    lgb_params = {**params["params"], "verbose": -1, "metric": "binary_logloss"}
    booster = lgb.train(lgb_params, dtrain, num_boost_round=int(params["num_boost_round"]),
                        valid_sets=[dvalid], valid_names=["holdout"],
                        callbacks=[lgb.early_stopping(int(params["early_stopping"]), verbose=False),
                                   lgb.log_evaluation(int(params["log_every"]))])
    best_iteration = booster.best_iteration or booster.current_iteration()
    del Xp, Xv
    logger.info(f"tournament: best iteration {best_iteration}")

    val = load_table("val", cfg.data)
    if val.features != features:
        raise ValueError(f"Feature mismatch train/val: {set(features) ^ set(val.features)}")
    base_val = _base_scores(val.frame, "val", params["base"])
    pred = rerank(val.X, val.frame, features, base_val, booster, pair_features,
                  int(params["top_n"]))
    runner = Runner(cfg, out, None, val.y, val.feed, [HOOKS.build(h) for h in cfg.hooks])
    for hook in runner.hooks:
        hook.before_run(runner)
    runner.evaluate(0, lambda _: pred)

    def save(folder: Path):
        folder.mkdir(parents=True, exist_ok=True)
        booster.save_model(str(folder / "model.txt"), num_iteration=best_iteration)
        meta = {"type": "tournament", "features": features, "pair_features": pair_features,
                "base": params["base"], "top_n": int(params["top_n"]),
                "best_iteration": best_iteration, "pair_extras": list(PAIR_EXTRAS)}
        (folder / "model.json").write_text(json.dumps(meta, indent=1))

    train_info = {
        "rows": int(len(yp)), "pairs": int(len(yp)), "holdout_pairs": int(len(yv)),
        "feeds": len(train_feeds), "holdout_feeds": len(holdout_feeds),
        "pair_features": len(pair_features) + len(PAIR_EXTRAS),
        "base": params["base"], "top_n": int(params["top_n"]),
        "neg_per_positive": int(params["neg_per_positive"]),
        "best_iteration": int(best_iteration),
    }
    finish(cfg, out, runner, val.frame, train_info, train_info["pair_features"], time.time() - started,
           save, None)
    logger.remove(sink)
    return runner.results


def predict_tournament(model_dir: Path, split: str, data_cfg: dict) -> pl.DataFrame:
    """Score a split with a trained tournament model: base top-N order is replaced."""
    meta = json.loads((Path(model_dir) / "model.json").read_text())
    if meta.get("type") != "tournament":
        raise ValueError(f"{model_dir}: not a tournament model")
    booster = lgb.Booster(model_file=str(Path(model_dir) / "model.txt"))
    table = load_table(split, data_cfg)
    missing = set(meta["features"]) - set(table.frame.columns)
    if missing:
        raise ValueError(f"Features missing in {split}: {sorted(missing)[:10]}")
    base = _base_scores(table.frame, split, meta["base"])
    X = table.frame.select(pl.col(meta["features"]).cast(pl.Float32)).to_numpy()
    score = rerank(X, table.frame, meta["features"], base, booster,
                   meta["pair_features"], int(meta["top_n"]))
    return table.keys.with_columns(pl.Series("score", score))
