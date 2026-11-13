_base_ = ["../E-20261113-lgb-item-stats/config.py"]

experiment = dict(
    id="E-20261113-lgb-item-stats-s2",
    hypothesis="H-018",  # id from HYPOTHESES.md
    owner="MonoBear123",
    seed=7,
    baseline="E-20261113-lgb-item-stats",    # experiment id to compare with (paired bootstrap on val)
)

# H-018 (b): item-stats with another seed -- negative sample (experiment.seed) and LightGBM
# bagging / feature sampling (params.seed). Nothing else changes. A member for seed averaging.
model = dict(params=dict(seed=7))
