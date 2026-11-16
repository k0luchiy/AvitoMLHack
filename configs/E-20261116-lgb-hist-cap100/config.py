_base_ = ["../E-20261116-lgb-item-stats-40/config.py"]

experiment = dict(
    id="E-20261116-lgb-hist-cap100",
    hypothesis="H-033",  # id from HYPOTHESES.md
    owner="Sisyphus",
    seed=42,
    baseline="E-20261116-lgb-item-stats-40",    # experiment id to compare with (paired bootstrap on val)
)

data = dict(feature_version="v3_cap100")  # built with --history-cap 100
