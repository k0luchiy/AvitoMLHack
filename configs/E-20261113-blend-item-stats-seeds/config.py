_base_ = ["../E-20261113-lgb-item-stats/config.py"]

experiment = dict(
    id="E-20261113-blend-item-stats-seeds",
    hypothesis="H-018",  # id from HYPOTHESES.md
    owner="MonoBear123",
    seed=42,
    baseline="E-20261113-lgb-item-stats",    # experiment id to compare with (paired bootstrap on val)
)

# H-018 (b): seed averaging -- equal-weight mean of in-feed z-scores of item-stats seed 42 and seed 7.
blend = dict(members=["E-20261113-lgb-item-stats", "E-20261113-lgb-item-stats-s2"], weights=None)
