_base_ = ["../E-20261116-lgb-item-stats-40/config.py"]

experiment = dict(
    id="E-20261120-lgb-sizeweight-a10",
    hypothesis="H-048",  # id from HYPOTHESES.md
    owner="k0luchiy",
    seed=42,
    baseline="E-20261116-lgb-item-stats-40",    # experiment id to compare with (paired bootstrap on val)
)

data = dict(feed_weight="size_power", feed_weight_alpha=1.0)
