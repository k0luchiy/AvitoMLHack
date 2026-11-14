_base_ = ["../E-20261114-lgb-covis/config.py", "../_base_/catboost.py"]

experiment = dict(
    id="E-20261114-cb-covis",
    hypothesis="H-008",  # id from HYPOTHESES.md
    owner="MonoBear123",
    seed=42,
    baseline="E-20261114-lgb-covis",    # experiment id to compare with (paired bootstrap on val)
)
