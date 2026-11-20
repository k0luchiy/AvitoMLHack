import numpy as np
import pytest

from avito_rank.training.weights import size_power_weights


def test_size_power_upweights_large_feeds_and_keeps_mean():
    sizes = np.array([5.0, 50.0, 300.0])
    w = size_power_weights(sizes, 0.5, low=0.1, high=10.0)
    assert w[0] < w[1] < w[2]
    assert np.isclose(w.mean(), 1.0)
    assert np.isclose(w[-1] / w[0], np.sqrt(300 / 5), rtol=1e-6)


def test_size_power_clips_extremes():
    w = size_power_weights(np.array([1.0, 1000.0]), 1.0, low=0.5, high=1.5)
    assert w.max() <= 1.6  # normalized mean shifts the clipped values slightly


def test_size_power_rejects_bad_sizes():
    with pytest.raises(ValueError):
        size_power_weights(np.array([]), 0.5)
