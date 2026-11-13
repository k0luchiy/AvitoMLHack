_base_ = ["../E-20261113-lgb-item-stats/config.py"]

experiment = dict(
    id="E-20261113-blend-stats-feeds-posbias",
    hypothesis="H-018",  # id from HYPOTHESES.md
    owner="MonoBear123",
    seed=42,
    baseline="E-20261113-lgb-item-stats",    # experiment id to compare with (paired bootstrap on val)
)

# H-018: equal-weight mean of in-feed z-scores; the position-unbiased LambdaRank (H-019) is added
# to the item-stats + more-feeds pair. Composition fixed before the run (and before H-020 results).
blend = dict(
    members=["E-20261113-lgb-item-stats", "E-20261113-lgb-more-feeds", "E-20261113-lgb-position-unbiased"],
    weights=None,
)
