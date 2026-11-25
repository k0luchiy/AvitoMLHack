_base_ = ["../E-20261124-lgb-item-stats-full/config.py"]

experiment = dict(
    id="E-20261124-blend-512-2",
    hypothesis="H-018",
    owner="k0luchiy",
    seed=42,
    baseline="E-20261124-lgb-covis-full",
)

# Two full-data models; equal weights, z-scores inside each feed.
blend = dict(members=[
    "E-20261124-lgb-item-stats-full",
    "E-20261124-lgb-covis-full",
], weights=None)
