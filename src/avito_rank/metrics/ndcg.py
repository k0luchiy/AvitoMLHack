"""NDCG exactly as the official calculate_metrics.py: binary gains, log2 discounts,
pessimistic ties (negatives before positives on equal score), NDCG=1 for feeds
without positives, unweighted mean over feeds."""
import numpy as np

_DISC = 1.0 / np.log2(np.arange(2, 4098))
_IDCG = np.concatenate([[0.0], np.cumsum(_DISC)])


def ndcg_per_feed(feed: np.ndarray, score: np.ndarray, target: np.ndarray, top: int | None = None):
    """Returns (feed ids in sorted order, NDCG per feed)."""
    feed = np.asarray(feed)
    order = np.lexsort((np.asarray(target), -np.asarray(score, dtype=np.float64), feed))
    f = feed[order]
    t = np.asarray(target)[order].astype(np.float64)
    starts = np.r_[0, np.flatnonzero(f[1:] != f[:-1]) + 1]
    sizes = np.diff(np.r_[starts, len(f)])
    position = np.arange(len(f)) - np.repeat(starts, sizes)
    gain = t * _DISC[position]
    positives = np.add.reduceat(t, starts).astype(np.int64)
    if top is not None:
        gain[position >= top] = 0.0
        positives = np.minimum(positives, top)
    dcg = np.add.reduceat(gain, starts)
    idcg = _IDCG[positives]
    values = np.ones_like(dcg)
    np.divide(dcg, idcg, out=values, where=idcg > 0)
    return f[starts], values


def ndcg(feed, score, target, top: int | None = None) -> float:
    return float(ndcg_per_feed(feed, score, target, top)[1].mean())


def ndcg_report(feed, score, target) -> dict:
    return {
        "ndcg": ndcg(feed, score, target),
        "ndcg_at_10": ndcg(feed, score, target, 10),
        "ndcg_at_30": ndcg(feed, score, target, 30),
    }


def paired_bootstrap(feed, score_a, score_b, target, n: int = 1000, seed: int = 0,
                     top: int | None = None) -> dict:
    """Bootstrap over feeds of NDCG(b) - NDCG(a). Val has only ~14k feeds, so check
    that the confidence interval excludes zero before trusting a small gain.
    `top` computes the same difference for NDCG@top (e.g. 30 for the tournament gate)."""
    _, a = ndcg_per_feed(feed, score_a, target, top)
    _, b = ndcg_per_feed(feed, score_b, target, top)
    diff = b - a
    rng = np.random.default_rng(seed)
    samples = diff[rng.integers(0, len(diff), size=(n, len(diff)))].mean(axis=1)
    low, high = np.quantile(samples, [0.025, 0.975])
    return {"delta": float(diff.mean()), "ci95": [float(low), float(high)], "p_le_0": float((samples <= 0).mean())}
