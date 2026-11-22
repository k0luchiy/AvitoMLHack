_base_ = ["../E-20261116-lgb-item-stats-40/config.py"]

experiment = dict(
    id="E-20261121-inversion-proxy",
    hypothesis="H-057",
    owner="k0luchiy",
    seed=42,
    baseline="E-20261116-lgb-item-stats-40",
)

# H-057 proxy: upweight negatives shown high in train (`pos` is train-only, loss-only).
# This is a sample-weight proxy for a weighted inversion loss, not a custom objective.
data = dict(feed_weight="inversion_proxy", inversion_alpha=1.0)
