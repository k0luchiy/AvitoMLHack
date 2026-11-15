_base_ = ["../E-20261113-lgb-item-stats/config.py"]

experiment = dict(
    id="E-20261115-lgb-item-stats-repro",
    hypothesis="H-003",  # id from HYPOTHESES.md
    owner="Sisyphus",
    seed=42,
    baseline="E-20261113-lgb-item-stats",    # experiment id to compare with (paired bootstrap on val)
)

data = dict(load_threads=2)
