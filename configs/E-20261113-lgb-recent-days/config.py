_base_ = ["../E-20261113-lgb-hist-v1/config.py"]

experiment = dict(
    id="E-20261113-lgb-recent-days",
    hypothesis="H-011",  # id from HYPOTHESES.md
    owner="MonoBear123",
    seed=42,
    baseline="E-20261113-lgb-hist-v1",    # experiment id to compare with (paired bootstrap on val)
)

# 17-19.09 are ~24% of train feeds: 170 shards give about as many feeds (~245k) as the
# baseline's 40 shards over all days, so only the time window changes.
data = dict(train_files=170, train_from="2026-09-17")
