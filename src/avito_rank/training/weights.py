"""Per-row sample weights that change how much each feed contributes to the loss.

The competition metric averages NDCG over feeds, while a ranking loss sees rows (and
positive-negative pairs). With a fixed negative budget, feeds with more positives still
contribute more rows/pairs. `balanced` makes every feed's total weight equal; `sqrt`
softens the same effect. Weights are normalized to mean 1 so the learning rate stays
comparable with an unweighted run.
"""
import numpy as np

MODES = ("balanced", "sqrt", "size_power", "single_pos", "error_aware", "inversion_proxy")


def feed_weights(groups: np.ndarray, mode: str) -> np.ndarray:
    """One weight per row from consecutive feed sizes (`groups`)."""
    groups = np.asarray(groups, dtype=np.int64)
    if groups.ndim != 1 or len(groups) == 0 or (groups <= 0).any():
        raise ValueError(f"groups must be a non-empty 1-D array of positive sizes, got {groups!r}")
    if mode == "balanced":
        per_feed = 1.0 / groups
    elif mode == "sqrt":
        per_feed = 1.0 / np.sqrt(groups)
    else:
        raise ValueError(f"feed_weight must be one of {MODES}, got {mode!r}")
    weights = np.repeat(per_feed, groups).astype(np.float64)
    return weights * (len(weights) / weights.sum())  # mean 1, same scale as unweighted


def size_power_weights(feed_size: np.ndarray, alpha: float = 0.5,
                       low: float = 0.5, high: float = 1.5) -> np.ndarray:
    """Mild upweighting of large feeds: (size / median)^alpha, clipped, mean 1."""
    size = np.asarray(feed_size, np.float64)
    if size.ndim != 1 or len(size) == 0 or (size <= 0).any():
        raise ValueError("feed_size must be a non-empty 1-D array of positive sizes")
    median = float(np.median(size))
    weights = np.power(size / median, float(alpha))
    weights = np.clip(weights, low, high)
    return weights * (len(weights) / weights.sum())


def single_pos_weights(positives_per_feed: np.ndarray, alpha: float = 1.0) -> np.ndarray:
    """H-051: upweight rows/feeds that contain exactly one positive."""
    p = np.asarray(positives_per_feed, np.float64)
    if p.ndim != 1 or len(p) == 0:
        raise ValueError("positives_per_feed must be a non-empty 1-D array")
    weights = 1.0 + float(alpha) * (p == 1).astype(np.float64)
    return weights * (len(weights) / weights.sum())


def inversion_proxy_weights(pos: np.ndarray, target: np.ndarray, alpha: float = 1.0) -> np.ndarray:
    """H-057 proxy: upweight negatives shown high in train (`pos` is train-only, loss-only)."""
    p = np.asarray(pos, np.float64)
    y = np.asarray(target)
    if p.ndim != 1 or y.ndim != 1 or len(p) != len(y) or len(p) == 0:
        raise ValueError("pos and target must be non-empty arrays of the same length")
    neg = y == 0
    weights = np.ones(len(y), np.float64)
    weights[neg] += float(alpha) / np.log2(np.maximum(p[neg], 0) + 2.0)
    return weights * (len(weights) / weights.sum())


def error_aware_weights(loss_per_feed: np.ndarray, alpha: float = 1.0, top_q: float = 0.2) -> np.ndarray:
    """H-056: upweight feeds with high OOF base NDCG loss."""
    loss = np.asarray(loss_per_feed, np.float64)
    if loss.ndim != 1 or len(loss) == 0:
        raise ValueError("loss_per_feed must be a non-empty 1-D array")
    if not (0 < top_q <= 1):
        raise ValueError("top_q must be in (0, 1]")
    threshold = float(np.quantile(loss, 1.0 - top_q))
    weights = 1.0 + float(alpha) * (loss >= threshold).astype(np.float64)
    return weights * (len(weights) / weights.sum())
