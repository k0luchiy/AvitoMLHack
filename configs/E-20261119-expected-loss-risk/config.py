_base_ = ["../E-20261116-lgb-item-stats-40/config.py"]

experiment = dict(
    id="E-20261119-expected-loss-risk",
    hypothesis="H-040",  # id from HYPOTHESES.md
    owner="k0luchiy",
    seed=42,
    baseline="E-20261116-blend-40-2",    # experiment id to compare with (paired bootstrap on val)
)

risk = dict(
    base_run="E-20261116-blend-40-2",
    folds=5,
    num_boost_round=150,
    calibration_bins=20,
    bin_width=0.05,
    lambda_grid=[0.0, 0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0],
    seed=0,
)
