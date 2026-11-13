_base_ = ["../E-20261113-lgb-item-stats/config.py"]

experiment = dict(
    id="E-20261113-lgb-viewed-negatives",
    hypothesis="H-020",  # id from HYPOTHESES.md
    owner="MonoBear123",
    seed=42,
    baseline="E-20261113-lgb-item-stats",    # experiment id to compare with (paired bootstrap on val)
)

# Train negatives only from the viewed part of the feed: pos <= last click pos + 10 (margin fixed
# before the run, no grid). Same 170 shards, 40 negatives per feed, features as item-stats.
data = dict(neg_viewed_margin=10)
