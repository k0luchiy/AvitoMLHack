_base_ = ["../E-20261114-lgb-covis/config.py"]

experiment = dict(
    id="E-20261114-blend-covis",
    hypothesis="H-018",  # id from HYPOTHESES.md
    owner="MonoBear123",
    seed=42,
    baseline="E-20261114-lgb-covis",    # experiment id to compare with (paired bootstrap on val)
)

blend = dict(
    members=["E-20261114-lgb-covis", "E-20261114-lgb-covis-s2", "E-20261114-lgb-covis-unbiased",
             "E-20261114-cb-covis"],
    weights=None,
)
