import numpy as np
import pytest

from avito_rank.training.weights import feed_weights


def _feed_totals(weights, groups):
    starts = np.r_[0, np.cumsum(groups)[:-1]]
    return np.add.reduceat(weights, starts)


def test_balanced_equalizes_feed_totals_and_keeps_mean_one():
    groups = np.array([2, 5, 1, 4])
    weights = feed_weights(groups, "balanced")
    assert weights.shape == (groups.sum(),)
    assert np.isclose(weights.mean(), 1.0)
    totals = _feed_totals(weights, groups)
    assert np.allclose(totals, totals[0])


def test_sqrt_softens_but_preserves_mean():
    groups = np.array([2, 5, 1, 4])
    weights = feed_weights(groups, "sqrt")
    assert np.isclose(weights.mean(), 1.0)
    totals = _feed_totals(weights, groups)
    assert totals[0] < totals[1]  # still proportional to feed size, but less than linearly
    assert totals[1] / totals[0] < groups[1] / groups[0]


@pytest.mark.parametrize("mode", ["nope", ""])
def test_unknown_mode_is_rejected(mode):
    with pytest.raises(ValueError):
        feed_weights(np.array([2, 3]), mode)


@pytest.mark.parametrize("groups", [np.array([]), np.array([2, 0]), np.array([[2, 3]])])
def test_invalid_groups_are_rejected(groups):
    with pytest.raises(ValueError):
        feed_weights(groups, "balanced")
