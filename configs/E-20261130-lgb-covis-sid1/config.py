_base_ = ["../E-20261124-lgb-covis-full/config.py"]

experiment = dict(
    id="E-20261130-lgb-covis-sid1",
    hypothesis="H-079",
    owner="k0luchiy",
    seed=42,
    baseline="E-20261124-lgb-covis-full",
)

data = dict(
    extra_feature_versions=["cf1", "sid1"],
)

checkpoint = dict(save_every=100, keep_last=2, save_best=True)
