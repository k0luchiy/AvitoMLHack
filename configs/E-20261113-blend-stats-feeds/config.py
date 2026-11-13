_base_ = ["../E-20261113-lgb-item-stats/config.py"]

experiment = dict(
    id="E-20261113-blend-stats-feeds",
    hypothesis="H-018",  # id from HYPOTHESES.md
    owner="MonoBear123",
    seed=42,
    baseline="E-20261113-lgb-item-stats",    # experiment id to compare with (paired bootstrap on val)
)

# H-018 (a): equal-weight mean of in-feed z-scores of two finished runs, composition fixed before
# the run (HYPOTHESES.md). Nothing is trained or tuned on val. Test: tools/predict.py for both
# members first (their test_pred.parquet), then for this config.
blend = dict(
    members=["E-20261113-lgb-item-stats", "E-20261113-lgb-more-feeds"],
    weights=None,
)
