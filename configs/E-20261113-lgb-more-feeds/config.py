_base_ = ["../E-20261113-lgb-item-stats/config.py"]

experiment = dict(
    id="E-20261113-lgb-more-feeds",
    hypothesis="H-009",  # id from HYPOTHESES.md
    owner="MonoBear123",
    seed=42,
    baseline="E-20261113-lgb-item-stats",    # experiment id to compare with (paired bootstrap on val)
)

# Twice as many 17-19.09 feeds (340 shards, ~500k feeds) at about the same number of rows:
# 12 sampled negatives per feed instead of 40 (memory is at 13.5 of 15 GB already).
data = dict(train_files=340, neg_per_feed=12)
