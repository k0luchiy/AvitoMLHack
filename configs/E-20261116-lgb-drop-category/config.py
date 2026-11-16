_base_ = ["../E-20261116-lgb-item-stats-40/config.py"]

experiment = dict(
    id="E-20261116-lgb-drop-category",
    hypothesis="H-004",  # id from HYPOTHESES.md
    owner="Sisyphus",
    seed=42,
    baseline="E-20261116-lgb-item-stats-40",    # experiment id to compare with (paired bootstrap on val)
)

data = dict(drop_features=['category_id', 'cat_share_feed'])
