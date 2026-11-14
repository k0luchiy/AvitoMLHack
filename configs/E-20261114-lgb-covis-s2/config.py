_base_ = ["../E-20261114-lgb-covis/config.py"]

experiment = dict(
    id="E-20261114-lgb-covis-s2",
    hypothesis="H-018",  # id from HYPOTHESES.md
    owner="MonoBear123",
    seed=42,
    baseline="E-20261114-lgb-covis",    # experiment id to compare with (paired bootstrap on val)
)

model = dict(params=dict(seed=7))
