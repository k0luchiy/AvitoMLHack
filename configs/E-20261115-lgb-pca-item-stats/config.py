_base_ = ["../E-20261115-lgb-item-stats-repro/config.py"]

experiment = dict(
    id="E-20261115-lgb-pca-item-stats",
    hypothesis="H-015",  # id from HYPOTHESES.md
    owner="k0luchiy",
    seed=42,
    baseline="E-20261115-lgb-item-stats-repro",    # experiment id to compare with (paired bootstrap on val)
)

data = dict(extra_feature_versions=["v2"], load_threads=2)
