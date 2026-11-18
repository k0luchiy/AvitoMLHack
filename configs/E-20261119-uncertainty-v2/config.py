_base_ = ["../E-20261116-lgb-item-stats-40/config.py"]

experiment = dict(
    id="E-20261119-uncertainty-v2",
    hypothesis="H-038",  # id from HYPOTHESES.md
    owner="k0luchiy",
    seed=42,
    baseline="E-20261116-blend-40-2",    # experiment id to compare with (paired bootstrap on val)
)

uncertainty_v2 = dict(
    base_run="E-20261116-blend-40-2",
    folds=5,
    modes=["error", "topk10", "topk30", "abs_error", "feed", "ensemble"],
    error_threshold=0.5,
    topk=[10, 30],
    quantile=0.9,
    num_boost_round=120,
    calibration_bins=20,
    bin_width=0.05,
    seed=0,
)
