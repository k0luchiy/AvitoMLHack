_base_ = ["../E-20261124-lgb-covis-full/config.py"]

experiment = dict(
    id="E-20261124-lgb-covis-seed44",
    hypothesis="H-018",
    owner="k0luchiy",
    seed=42,
    baseline="E-20261124-lgb-covis-full",
)

model = dict(params=dict(seed=44, bagging_seed=44, feature_fraction_seed=44))
