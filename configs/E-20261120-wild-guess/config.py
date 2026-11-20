_base_ = ["../E-20261116-lgb-item-stats-40/config.py"]

experiment = dict(
    id="E-20261120-wild-guess",
    hypothesis="H-049",  # id from HYPOTHESES.md
    owner="k0luchiy",
    seed=42,
    baseline="E-20261116-blend-40-2",    # experiment id to compare with (paired bootstrap on val)
)

wild_guess = dict(
    base_run="E-20261116-blend-40-2",
    stage2_run="E-20261116-cv-stage2-blend40",
    folds=5,
    error_threshold=0.5,
    num_boost_round=120,
    lambda_grid=[0.0, 0.1, 0.2, 0.4, 0.6, 0.8, 1.0],
    threshold_grid=[0.0, 0.2, 0.4, 0.6, 0.8],
    seed=0,
)
