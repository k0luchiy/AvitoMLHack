_base_ = ["../E-20261124-lgb-item-stats-full/config.py"]

experiment = dict(
    id="E-20261124-blend-top3",
    hypothesis="H-018",  # blending of dissimilar models
    owner="k0luchiy",
    seed=42,
    baseline="E-20261124-lgb-covis-full",
)

blend = dict(members=[
    "E-20261124-lgb-item-stats-full",
    "E-20261124-lgb-covis-full",
    "E-20261124-cb-covis-full",
], weights=None)
