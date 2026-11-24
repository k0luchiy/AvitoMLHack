_base_ = ["../E-20261116-lgb-item-stats-40/config.py"]

experiment = dict(
    id="E-20261124-lgb-item-stats-full",
    hypothesis="H-003",  # item statistics from train
    owner="k0luchiy",
    seed=42,
    baseline="E-20261115-lgb-item-stats-repro",  # 170 shards, val NDCG 0.37124
)

# All 512 train shards. `train_files=0` means "do not slice the cache";
# the cache must contain all 512 parquet shards (verified on the cluster).
# Run WITHOUT --set so the result is kept in README/HYPOTHESES.md.
data = dict(train_files=0)
