"""Position/rank uncertainty from quantiles of the rank residual.

The target is not the binary click itself: quantiles of a Bernoulli variable collapse to
0/1. For a base score we first compute its within-feed percentile `u` (1 = top, 0 = bottom),
then model the residual `r = target - u`:

  * a positive at the top has r ~ 0, a positive at the bottom r ~ +1;
  * a negative at the top has r ~ -1, a negative at the bottom r ~ 0.

Two quantile models (e.g. q=0.1 and q=0.9) predict conditional quantiles of r. Their width
is the uncertainty of the position/rank; `confidence = 1 - width / 2` maps [0, 2] to [1, 0].
"""
import numpy as np
import polars as pl

_DISCOUNT = 1.0 / np.log2(np.arange(2, 4098))


def rank_percentiles(scores: np.ndarray, feed: np.ndarray) -> np.ndarray:
    """Within-feed percentile in [0, 1]: top score = 1, bottom = 0 (average ranks for ties)."""
    frame = pl.DataFrame({"feed_id": np.asarray(feed), "score": np.asarray(scores, np.float64)})
    denominator = (pl.len().over("feed_id") - 1).clip(1, None)
    return frame.with_columns(
        ((pl.col("score").rank("average").over("feed_id") - 1) / denominator)
        .cast(pl.Float32).alias("u")
    )["u"].to_numpy()


def rank_residual(target: np.ndarray, scores: np.ndarray, feed: np.ndarray) -> np.ndarray:
    """r = target - within-feed score percentile."""
    return np.asarray(target, np.float32) - rank_percentiles(scores, feed)


def confidence_from_quantiles(q_low: np.ndarray, q_high: np.ndarray) -> np.ndarray:
    """Confidence in [0, 1] from an interval width in residual units (range [-1, 1])."""
    width = np.clip(np.asarray(q_high, np.float32) - np.asarray(q_low, np.float32), 0.0, 2.0)
    return np.clip(1.0 - width / 2.0, 0.0, 1.0)


def pinball_loss(target: np.ndarray, prediction: np.ndarray, quantile: float) -> np.ndarray:
    delta = np.asarray(target, np.float64) - np.asarray(prediction, np.float64)
    return np.maximum(quantile * delta, (quantile - 1.0) * delta)


def confidence_bins(values: np.ndarray, width: float = 0.05) -> np.ndarray:
    """0-based 5% bins: 0 = [0, 0.05), ..., 19 = [0.95, 1.0]."""
    bins = np.floor(np.clip(values, 0.0, 1.0) / width).astype(np.int64)
    return np.minimum(bins, int(round(1.0 / width)) - 1)


def bin_label(index: int, width: float = 0.05) -> str:
    return f"{100 * index * width:.0f}-{100 * (index + 1) * width:.0f}%"


def ndcg_loss_attribution(target: np.ndarray, scores: np.ndarray, feed: np.ndarray) -> np.ndarray:
    """Per-candidate share of the feed's NDCG loss (0 for negatives).

    Ideal order puts all positives first. A positive ranked too low gets the lost discount
    divided by the feed's IDCG; the sum over positives equals `1 - NDCG` of the feed. With
    only binary gains this is an exact attribution for positive rows; negatives contribute
    indirectly by pushing positives down, so they get 0 here.
    """
    target = np.asarray(target)
    scores = np.asarray(scores, np.float64)
    feed = np.asarray(feed)
    loss = np.zeros(len(target), np.float64)
    order = np.lexsort((target, -scores, feed))
    f = feed[order]
    starts = np.r_[0, np.flatnonzero(f[1:] != f[:-1]) + 1]
    ends = np.r_[starts[1:], len(f)]
    for start, end in zip(starts, ends):
        part = order[start:end]
        y = target[part]
        positives = np.flatnonzero(y == 1)
        if len(positives) == 0:
            continue
        idcg = float(_DISCOUNT[: len(positives)].sum())
        for ideal_rank, local_pos in enumerate(positives, start=1):
            actual_rank = local_pos + 1
            lost = max(0.0, _DISCOUNT[ideal_rank - 1] - _DISCOUNT[actual_rank - 1])
            loss[part[local_pos]] = lost / idcg
    return loss.astype(np.float32)


def feed_ndcg_loss(target: np.ndarray, scores: np.ndarray, feed: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per-feed NDCG loss (1 - NDCG) and top-1 miss flag."""
    from .metrics.ndcg import ndcg_per_feed

    feed_ids, values = ndcg_per_feed(feed, scores, target)
    target = np.asarray(target)
    scores = np.asarray(scores, np.float64)
    feed = np.asarray(feed)
    top_miss = {}
    order = np.lexsort((target, -scores, feed))
    f = feed[order]
    starts = np.r_[0, np.flatnonzero(f[1:] != f[:-1]) + 1]
    ends = np.r_[starts[1:], len(f)]
    for start, end in zip(starts, ends):
        part = order[start:end]
        top_miss[int(feed[part[0]])] = bool(target[part[0]] == 0)
    return feed_ids, 1.0 - values, np.asarray([top_miss[int(fid)] for fid in feed_ids])


def spearman_correlation(a: np.ndarray, b: np.ndarray) -> float:
    """Spearman correlation via ranks (avoids a scipy dependency in the core package)."""
    a = np.asarray(a, np.float64)
    b = np.asarray(b, np.float64)
    if len(a) < 2 or np.std(a) == 0 or np.std(b) == 0:
        return float("nan")
    rank_a = np.argsort(np.argsort(a, kind="stable"), kind="stable")
    rank_b = np.argsort(np.argsort(b, kind="stable"), kind="stable")
    return float(np.corrcoef(rank_a, rank_b)[0, 1])


def rank_positions(scores: np.ndarray, feed: np.ndarray) -> np.ndarray:
    """1-based descending rank within feed (1 = highest score, ties by average rank)."""
    frame = pl.DataFrame({"feed_id": np.asarray(feed), "score": np.asarray(scores, np.float64)})
    return frame.with_columns(
        (pl.len().over("feed_id") + 1 - pl.col("score").rank("average").over("feed_id"))
        .cast(pl.Float32).alias("rank")
    )["rank"].to_numpy()


def isotonic_calibration(prediction: np.ndarray, target: np.ndarray, bins: int = 20) -> tuple[np.ndarray, np.ndarray]:
    """Monotone piecewise-linear calibration fitted by pooling adjacent violators."""
    prediction = np.asarray(prediction, np.float64)
    target = np.asarray(target, np.float64)
    order = np.argsort(prediction, kind="stable")
    p, y = prediction[order], target[order]
    count = min(bins, len(p))
    groups = np.array_split(np.arange(len(p)), count) if count else []
    blocks = [[float(p[g].mean()), float(y[g].mean()), int(len(g))] for g in groups if len(g)]
    i = 0
    while i < len(blocks) - 1:
        if blocks[i][1] <= blocks[i + 1][1]:
            i += 1
        else:
            x1, y1, w1 = blocks[i]
            x2, y2, w2 = blocks[i + 1]
            blocks[i] = [(x1 * w1 + x2 * w2) / (w1 + w2), (y1 * w1 + y2 * w2) / (w1 + w2), w1 + w2]
            del blocks[i + 1]
            i = max(i - 1, 0)
    xs = np.asarray([b[0] for b in blocks], np.float64)
    ys = np.asarray([b[1] for b in blocks], np.float64)
    xs = np.maximum.accumulate(xs + np.arange(len(xs)) * 1e-12)  # strictly non-decreasing for interp
    return xs, np.clip(ys, 0.0, 1.0)


def apply_calibration(prediction: np.ndarray, xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
    return np.clip(np.interp(np.asarray(prediction, np.float64), xs, ys), 0.0, 1.0)


def brier_score(target: np.ndarray, probability: np.ndarray) -> float:
    return float(np.mean((np.asarray(probability, np.float64) - np.asarray(target, np.float64)) ** 2))


def expected_calibration_error(target: np.ndarray, probability: np.ndarray, bins: int = 20) -> float:
    target = np.asarray(target, np.float64)
    probability = np.asarray(probability, np.float64)
    bins = np.minimum((np.clip(probability, 0, 1) * bins).astype(int), bins - 1)
    total = 0.0
    for b in range(int(bins.max()) + 1):
        mask = bins == b
        if mask.any():
            total += mask.mean() * abs(target[mask].mean() - probability[mask].mean())
    return float(total)
