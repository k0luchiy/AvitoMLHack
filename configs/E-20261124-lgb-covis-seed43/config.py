_base_ = ["../E-20261124-lgb-covis-full/config.py"]

experiment = dict(
    id="E-20261124-lgb-covis-seed43",
    hypothesis="H-018",
    owner="k0luchiy",
    seed=42,  # data seed stays fixed: the same rows, only model randomness changes
    baseline="E-20261124-lgb-covis-full",
)

model = dict(params=dict(seed=43, bagging_seed=43, feature_fraction_seed=43))
