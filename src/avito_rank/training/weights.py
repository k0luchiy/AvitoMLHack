"""Per-row sample weights that change how much each feed contributes to the loss.

The competition metric averages NDCG over feeds, while a ranking loss sees rows (and
positive-negative pairs). With a fixed negative budget, feeds with more positives still
contribute more rows/pairs. `balanced` makes every feed's total weight equal; `sqrt`
softens the same effect. Weights are normalized to mean 1 so the learning rate stays
comparable with an unweighted run.
"""
import numpy as np

MODES = ("balanced", "sqrt")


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
