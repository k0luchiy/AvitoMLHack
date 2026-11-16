_base_ = ["../E-20261116-lgb-item-stats-40/config.py"]

experiment = dict(
    id="E-20261116-lgb-neg80",
    hypothesis="H-036",  # id from HYPOTHESES.md
    owner="Sisyphus",
    seed=42,
    baseline="E-20261116-lgb-item-stats-40",    # experiment id to compare with (paired bootstrap on val)
)

data = dict(neg_per_feed=80)
