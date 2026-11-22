_base_ = ["../E-20261116-lgb-item-stats-40/config.py"]

experiment = dict(
    id="E-20261121-large-neg40",
    hypothesis="H-050",
    owner="k0luchiy",
    seed=42,
    baseline="E-20261116-lgb-item-stats-40",
)

# H-050: small feeds keep the baseline budget of 40 negatives; large feeds (>100) get 80.
data = dict(neg_per_feed_large=80, large_feed_threshold=100)
