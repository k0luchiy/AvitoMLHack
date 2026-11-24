_base_ = ["../E-20261114-cb-covis/config.py"]

experiment = dict(
    id="E-20261124-cb-covis-full",
    hypothesis="H-008",  # CatBoost YetiRank
    owner="k0luchiy",
    seed=42,
    baseline="E-20261124-lgb-item-stats-full",
)

# CatBoost on the same covis features, all 512 shards.
data = dict(train_files=0)
