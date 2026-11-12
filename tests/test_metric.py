import numpy as np
import pytest

from avito_rank.metrics import ndcg, paired_bootstrap


def reference(feed, score, target, cutoff=None):
    """Independent per-group loop, same as the NumPy check in the official calculate_metrics.py."""
    order = np.argsort(feed, kind="stable")
    feed, score, target = feed[order], score[order].astype(np.float64), target[order]
    bounds = np.r_[0, np.flatnonzero(feed[1:] != feed[:-1]) + 1, len(feed)]
    values = []
    for start, end in zip(bounds[:-1], bounds[1:]):
        labels = target[start:end]
        ranked = labels[np.lexsort((labels, -score[start:end]))]
        ideal = np.sort(labels)[::-1]
        disc = 1 / np.log2(np.arange(end - start) + 2)
        denom = np.dot(ideal[:cutoff], disc[:cutoff])
        values.append(np.dot(ranked[:cutoff], disc[:cutoff]) / denom if denom else 1.0)
    return float(np.mean(values))


@pytest.mark.parametrize("cutoff", [None, 10, 30])
def test_matches_reference_with_ties(cutoff):
    rng = np.random.default_rng(0)
    feed = rng.integers(0, 300, 20000)
    score = rng.integers(0, 5, 20000).astype(np.float32)  # many exact ties
    target = (rng.random(20000) < 0.05).astype(np.int8)
    assert ndcg(feed, score, target, cutoff) == pytest.approx(reference(feed, score, target, cutoff), abs=1e-12)


def test_ties_are_pessimistic_and_empty_feed_is_one():
    feed = np.array([1, 1, 2, 2])
    target = np.array([1, 0, 0, 0])
    tied = ndcg(feed, np.zeros(4), target)
    assert tied == pytest.approx((1 / np.log2(3) + 1.0) / 2)  # positive placed after the negative; feed 2 has no positives


def test_paired_bootstrap_detects_improvement():
    rng = np.random.default_rng(1)
    feed = np.repeat(np.arange(2000), 20)
    target = (rng.random(len(feed)) < 0.05).astype(np.int8)
    noise = rng.random(len(feed))
    result = paired_bootstrap(feed, noise, noise + 2.0 * target, target, n=200)
    assert result["delta"] > 0 and result["ci95"][0] > 0
