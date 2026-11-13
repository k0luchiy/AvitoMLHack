_base_ = ["../E-20261113-lgb-item-stats/config.py"]

experiment = dict(
    id="E-20261113-blend-4",
    hypothesis="H-018",  # id from HYPOTHESES.md
    owner="MonoBear123",
    seed=42,
    baseline="E-20261113-lgb-item-stats",    # experiment id to compare with (paired bootstrap on val)
)

# H-018: the three-model blend (E-20261113-blend-stats-feeds-posbias) plus the second seed of the
# position-unbiased LambdaRank. Equal weights over the four runs; composition fixed before the run.
blend = dict(
    members=["E-20261113-lgb-item-stats", "E-20261113-lgb-more-feeds",
             "E-20261113-lgb-position-unbiased", "E-20261113-lgb-position-unbiased-s2"],
    weights=None,
)
