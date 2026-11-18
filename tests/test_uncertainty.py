import numpy as np
import pytest

from avito_rank.uncertainty import (
    bin_label,
    confidence_bins,
    confidence_from_quantiles,
    ndcg_loss_attribution,
    pinball_loss,
    rank_percentiles,
    rank_residual,
)


def test_rank_percentiles_are_within_feed():
    feed = np.array([1, 1, 1, 2, 2])
    scores = np.array([30, 20, 10, 5, 9])
    u = rank_percentiles(scores, feed)
    assert u.tolist() == pytest.approx([1.0, 0.5, 0.0, 0.0, 1.0])


def test_rank_residual_marks_top_negative_and_bottom_positive():
    feed = np.array([1, 1, 1, 1])
    scores = np.array([4, 3, 2, 1])
    target = np.array([0, 1, 0, 1])
    residual = rank_residual(target, scores, feed)
    assert residual.tolist() == pytest.approx([-1.0, 1 / 3, -1 / 3, 1.0])


def test_confidence_from_width():
    confidence = confidence_from_quantiles(np.array([-0.5, -0.1, -1.0]), np.array([0.5, 0.1, 1.0]))
    assert confidence.tolist() == pytest.approx([0.5, 0.9, 0.0])


def test_five_percent_bins_cover_edges():
    bins = confidence_bins(np.array([0.0, 0.049, 0.05, 0.999, 1.0]))
    assert bins.tolist() == [0, 0, 1, 19, 19]
    assert bin_label(0) == "0-5%" and bin_label(19) == "95-100%"


def test_ndcg_loss_attribution_matches_feed_loss():
    feed = np.array([1, 1, 1])
    scores = np.array([3.0, 2.0, 1.0])
    target = np.array([0, 1, 0])
    loss = ndcg_loss_attribution(target, scores, feed)
    ndcg = 1 / np.log2(3)
    assert loss.sum() == pytest.approx(1 - ndcg)
    assert loss[1] == pytest.approx(1 - ndcg)  # only the positive is attributed


def test_pinball_is_asymmetric():
    under = pinball_loss(np.array([1.0]), np.array([0.0]), 0.9)[0]
    over = pinball_loss(np.array([0.0]), np.array([1.0]), 0.9)[0]
    assert under == pytest.approx(0.9) and over == pytest.approx(0.1)


def test_spearman_correlation_is_rank_based():
    from avito_rank.uncertainty import spearman_correlation

    a = np.array([1.0, 2.0, 3.0, 4.0])
    b = np.array([10.0, 20.0, 30.0, 40.0])
    assert spearman_correlation(a, b) == pytest.approx(1.0)
    assert spearman_correlation(a, -b) == pytest.approx(-1.0)


def test_rank_positions_and_topk_label_inputs():
    from avito_rank.uncertainty import rank_positions

    feed = np.array([1, 1, 1, 2, 2])
    scores = np.array([30, 20, 10, 5, 9])
    assert rank_positions(scores, feed).tolist() == [1.0, 2.0, 3.0, 2.0, 1.0]


def test_isotonic_calibration_is_monotone():
    from avito_rank.uncertainty import apply_calibration, isotonic_calibration

    pred = np.array([0.1, 0.2, 0.3, 0.7, 0.8, 0.9])
    target = np.array([0, 0, 1, 1, 0, 1])
    xs, ys = isotonic_calibration(pred, target)
    calibrated = apply_calibration(pred, xs, ys)
    assert np.all(np.diff(ys) >= -1e-12)
    assert np.all(np.diff(calibrated) >= -1e-12)
