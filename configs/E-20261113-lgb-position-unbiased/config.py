_base_ = ["../E-20261113-lgb-item-stats/config.py"]

experiment = dict(
    id="E-20261113-lgb-position-unbiased",
    hypothesis="H-019",  # id from HYPOTHESES.md
    owner="MonoBear123",
    seed=42,
    baseline="E-20261113-lgb-item-stats",    # experiment id to compare with (paired bootstrap on val)
)

# Unbiased LambdaRank: train `pos` (positions >= 100 merged into one bucket) goes only to the
# LightGBM loss via Dataset(position=...); not a feature, val/test never read it. Rest as item-stats.
model = dict(position_max=100)
