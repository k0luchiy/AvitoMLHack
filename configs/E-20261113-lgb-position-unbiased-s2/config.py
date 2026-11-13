_base_ = ["../E-20261113-lgb-position-unbiased/config.py"]

experiment = dict(
    id="E-20261113-lgb-position-unbiased-s2",
    hypothesis="H-019",  # id from HYPOTHESES.md
    owner="MonoBear123",
    seed=7,
    baseline="E-20261113-lgb-item-stats",    # experiment id to compare with (paired bootstrap on val)
)

# Second seed of the position-unbiased LambdaRank (H-019 inconclusive with seed 42): another negative
# sample (experiment.seed) and another LightGBM bagging/feature sampling (params.seed). Nothing else changes.
model = dict(params=dict(seed=7))
