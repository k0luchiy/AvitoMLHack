_base_ = ["../E-20261119-lgb-relevance/config.py"]

experiment = dict(
    id="E-20261120-lgb-relevance-w10",
    hypothesis="H-047",  # id from HYPOTHESES.md
    owner="k0luchiy",
    seed=42,
    baseline="E-20261119-lgb-relevance",    # experiment id to compare with (paired bootstrap on val)
)

model = dict(params=dict(scale_pos_weight=10))
