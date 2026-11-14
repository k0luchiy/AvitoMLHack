_base_ = ["../E-20261113-lgb-item-stats/config.py"]

experiment = dict(
    id="E-20261114-lgb-hard-negatives",
    hypothesis="H-016",  # id from HYPOTHESES.md
    owner="MonoBear123",
    seed=42,
    baseline="E-20261113-lgb-item-stats",    # experiment id to compare with (paired bootstrap on val)
)

# H-016: of the 40 train negatives per feed, 20 hardest by mean in-feed rank of h_max and cos,
# the rest random (same feeds, same row budget as the baseline).
data = dict(neg_hard_per_feed=20)
