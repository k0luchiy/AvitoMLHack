_base_ = ["../E-20261116-lgb-item-stats-40/config.py"]

experiment = dict(
    id="E-20261116-blend-40-2",
    hypothesis="H-018",  # id from HYPOTHESES.md
    owner="k0luchiy",
    seed=42,
    baseline="E-20261116-lgb-item-stats-40",    # experiment id to compare with (paired bootstrap on val)
)

blend = dict(members=["E-20261116-lgb-item-stats-40", "E-20261113-lgb-hist-v1"], weights=None)
