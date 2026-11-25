_base_ = ["../E-20261124-lgb-covis-full/config.py"]

experiment = dict(
    id="E-20261126-tournament-top30-gate",
    hypothesis="H-066",
    owner="k0luchiy",
    seed=42,
    baseline="E-20261124-blend-top3",
)

# Gate before the 512-shard run: 170 shards is ~1/3 of the pairs and keeps the check cheap.
data = dict(train_files=170)

# Pairwise reranker over the base's top-30: differences of scalar features only, no base score.
tournament = dict(
    base="E-20261124-blend-top3",
    top_n=30,
    neg_per_positive=10,
    holdout_feeds=0.1,
    num_boost_round=400,
    early_stopping=50,
    log_every=50,
)
