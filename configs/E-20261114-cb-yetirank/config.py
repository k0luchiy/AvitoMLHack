_base_ = ["../E-20261113-lgb-item-stats/config.py", "../_base_/catboost.py"]

experiment = dict(
    id="E-20261114-cb-yetirank",
    hypothesis="H-008",  # id from HYPOTHESES.md
    owner="MonoBear123",
    seed=42,
    baseline="E-20261113-lgb-item-stats",    # experiment id to compare with (paired bootstrap on val)
)

# H-008: CatBoost YetiRank (configs/_base_/catboost.py) on exactly the item-stats data and features;
# the blend with the LightGBM members is a separate experiment.
