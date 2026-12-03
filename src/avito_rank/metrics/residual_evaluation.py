"""Evaluate aligned predictions on full validation and fixed feed-size strata."""
import numpy as np
import polars as pl

from .ndcg import ndcg_per_feed


def evaluate(target, predictions, public_counts, samples=2000, seed=42, min_delta=0.002):
    keys = ['feed_id', 'item_id']
    if target.select(keys).is_duplicated().any() or target.select(keys).null_count().sum_horizontal().item() != 0:
        raise ValueError('Invalid target keys')
    frame = target
    for name, pred in predictions.items():
        pred = pred.select(*keys, pl.col('score').cast(pl.Float64).alias(name))
        if pred.select(keys).is_duplicated().any() or pred.height != target.height:
            raise ValueError(f'{name}: duplicate or missing keys')
        if pred.filter(pl.col(name).is_null() | ~pl.col(name).is_finite()).height:
            raise ValueError(f'{name}: invalid scores')
        frame = frame.join(pred, on=keys, how='left', validate='1:1', maintain_order='left')
        if frame[name].null_count():
            raise ValueError(f'{name}: key coverage mismatch')
    info = frame.group_by("feed_id").agg(
        pl.len().alias("size"),
        pl.col("user_id").n_unique().alias("users"),
        pl.col("user_id").first(),
    ).sort("feed_id")
    invalid = (
        (pl.col("users") != 1) | pl.col("user_id").is_null()
        | (pl.col("size") < 5) | (pl.col("size") > 300)
    )
    if info.filter(invalid).height:
        raise ValueError("Invalid feed metadata")
    feed, y = frame['feed_id'].to_numpy(), frame['target'].to_numpy()
    if not np.isin(y, [0, 1]).all():
        raise ValueError('Invalid targets')
    sizes = info['size'].to_numpy()
    buckets = np.searchsorted([20, 50, 100], sizes)
    weights = np.asarray(public_counts, dtype=float)
    if weights.shape != (4,) or np.any(weights <= 0) or np.any(np.bincount(buckets, minlength=4) == 0):
        raise ValueError('Invalid public counts or missing size bucket')
    weights /= weights.sum()
    values = {}
    recalls = {}
    for name in predictions:
        score = frame[name].to_numpy()
        ids, ndcg = ndcg_per_feed(feed, score, y)
        if not np.array_equal(ids, info['feed_id'].to_numpy()):
            raise ValueError('Feed alignment failed')
        values[name] = ndcg
        # Match runner._slices: ordinal ties retain the target table row order.
        ranked = frame.select("feed_id", "target", name).with_columns(
            pl.col(name).rank("ordinal", descending=True).over("feed_id").alias("rank")
        )
        recall = ranked.group_by("feed_id").agg(
            pl.col("target").sum().alias("pos"),
            (pl.col("target") * (pl.col("rank") <= 30)).sum().alias("hits"),
        ).sort("feed_id")
        totals = recall["pos"].to_numpy()
        hits = recall["hits"].to_numpy()
        recalls[name] = np.divide(
            hits, totals, out=np.ones_like(hits, dtype=float), where=totals > 0
        )

    def weighted(v):
        return float(sum(weights[i] * v[buckets == i].mean() for i in range(4)))
    delta = values['candidate'] - values['baseline']
    # Sample users with replacement and retain all feeds for each sampled user.
    _, users = np.unique(info['user_id'].to_numpy(), return_inverse=True)
    sums = np.bincount(users, weights=delta)
    counts = np.bincount(users)
    rng = np.random.default_rng(seed)
    estimates = []
    for _ in range(samples):
        chosen = rng.integers(len(sums), size=len(sums))
        estimates.append(sums[chosen].sum() / counts[chosen].sum())
    ci = np.quantile(estimates, [0.025, 0.975]).tolist()
    aged = float((values['candidate_aged'] - values['baseline_aged']).mean())
    shifted = weighted(values['candidate']) - weighted(values['baseline'])
    long = buckets == 3
    recall_delta = float((recalls['candidate'][long] - recalls['baseline'][long]).mean())
    return {
        "baseline": float(values["baseline"].mean()),
        "candidate": float(values["candidate"].mean()),
        "delta": float(delta.mean()),
        "ci95_user_bootstrap": ci,
        "reweighted_baseline": weighted(values["baseline"]),
        "reweighted_candidate": weighted(values["candidate"]),
        "reweighted_delta": shifted,
        "aged_baseline": float(values["baseline_aged"].mean()),
        "aged_candidate": float(values["candidate_aged"].mean()),
        "aged_delta": aged,
        "long_recall_baseline": float(recalls["baseline"][long].mean()),
        "long_recall_candidate": float(recalls["candidate"][long].mean()),
        "long_recall_delta": recall_delta,
        "gate_passed": bool(
            delta.mean() >= min_delta and ci[0] > 0 and aged > 0 and recall_delta > 0
        ),
    }
