_base_ = ["../E-20261116-lgb-item-stats-40/config.py"]

experiment = dict(
    id="E-20261116-lgb-drop-weak",
    hypothesis="H-031",  # id from HYPOTHESES.md
    owner="Sisyphus",
    seed=42,
    baseline="E-20261116-lgb-item-stats-40",    # experiment id to compare with (paired bootstrap on val)
)

data = dict(drop_features=['f2', 'f4', 'cos', 'f2_rk', 'f2_dm', 'f4_rk', 'f4_dm', 'cos_rk', 'cos_dm'])
