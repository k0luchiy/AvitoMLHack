_base_ = ["../E-20261124-lgb-covis-full/config.py"]

experiment = dict(
    id="E-20261124-blend-covis-seeds",
    hypothesis="H-018",
    owner="k0luchiy",
    seed=42,
    baseline="E-20261124-lgb-covis-full",
)

# Five covis models: the original seed plus four model-seed variants on the same rows.
blend = dict(members=[
    "E-20261124-lgb-covis-full",
    "E-20261124-lgb-covis-seed43",
    "E-20261124-lgb-covis-seed44",
    "E-20261124-lgb-covis-seed45",
    "E-20261124-lgb-covis-seed46",
], weights=None)
