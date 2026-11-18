_base_ = ["../E-20261115-lgb-item-stats-repro/config.py"]

experiment = dict(
    id="E-20261116-lgb-item-stats-40",
    hypothesis="H-003",  # id from HYPOTHESES.md
    owner="k0luchiy",
    seed=42,
    baseline="",    # experiment id to compare with (paired bootstrap on val)
)

data = dict(train_files=40)
