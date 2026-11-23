_base_ = ["../E-20261124-blend-top3/config.py"]

experiment = dict(
    id="E-20261124-blend-with-nn",
    hypothesis="H-018",
    owner="k0luchiy",
    seed=42,
    baseline="E-20261124-blend-top3",
)

blend = dict(members=[
    "E-20261124-lgb-item-stats-full",
    "E-20261124-lgb-covis-full",
    "E-20261124-cb-covis-full",
    "E-20261124-nn-listwise-full",
], weights=None)
