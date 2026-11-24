_base_ = ["../E-20261124-blend-with-nn/config.py"]

experiment = dict(
    id="E-20261124-final-blend",
    hypothesis="H-018",
    owner="k0luchiy",
    seed=42,
    baseline="E-20261124-blend-with-nn",
)

blend = dict(members=[
    "E-20261124-lgb-item-stats-full",
    "E-20261124-lgb-covis-full",
    "E-20261124-cb-covis-full",
    "E-20261124-nn-listwise-full",
    "E-20261124-stage2-full",
    "E-20261124-kumo-full",
], weights=None)
