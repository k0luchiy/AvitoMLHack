_base_ = ["../E-20261116-lgb-item-stats-40/config.py"]

experiment = dict(
    id="E-20261121-single-pos-weight",
    hypothesis="H-051",
    owner="k0luchiy",
    seed=42,
    baseline="E-20261116-lgb-item-stats-40",
)

# H-051: upweight feeds with exactly one positive (they carry 74.9% of the NDCG loss).
data = dict(feed_weight="single_pos", pos_weight_alpha=1.0)
