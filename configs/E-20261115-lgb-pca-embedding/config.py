_base_ = ["../E-20261113-lgb-hist-v1/config.py"]

experiment = dict(
    id="E-20261115-lgb-pca-embedding",
    hypothesis="H-015",  # id from HYPOTHESES.md
    owner="Sisyphus",
    seed=42,
    baseline="E-20261113-lgb-hist-v1",    # experiment id to compare with (paired bootstrap on val)
)

data = dict(extra_feature_versions=["v2"])
