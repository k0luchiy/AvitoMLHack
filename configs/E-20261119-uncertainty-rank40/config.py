_base_ = ["../E-20261116-lgb-item-stats-40/config.py"]

experiment = dict(
    id="E-20261119-uncertainty-rank40",
    hypothesis="H-037",  # id from HYPOTHESES.md
    owner="k0luchiy",
    seed=42,
    baseline="E-20261116-blend-40-2",    # experiment id to compare with (paired bootstrap on val)
)

uncertainty = dict(
    base_run="E-20261116-blend-40-2",
    folds=5,
    quantiles=[0.1, 0.9],
    num_boost_round=100,
    bin_width=0.05,
    seed=0,
)
