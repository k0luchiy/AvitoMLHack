_base_ = ["../E-20261114-lgb-covis/config.py"]

experiment = dict(
    id="E-20261124-lgb-covis-full",
    hypothesis="H-023",  # co-visitation features
    owner="k0luchiy",
    seed=42,
    baseline="E-20261124-lgb-item-stats-full",
)

# All 512 shards; covis version cf1 must be built with --train-files 512.
data = dict(train_files=0)
