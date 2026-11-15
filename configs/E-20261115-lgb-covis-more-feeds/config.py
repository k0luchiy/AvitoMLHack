_base_ = ["../E-20261114-lgb-covis/config.py"]

experiment = dict(
    id="E-20261115-lgb-covis-more-feeds",
    hypothesis="H-009",  # id from HYPOTHESES.md
    owner="MonoBear123",
    seed=42,
    baseline="E-20261114-lgb-covis",    # experiment id to compare with (paired bootstrap on val)
)

# More feeds (H-009) on top of co-visitation: 340 shards instead of 170, 12 negatives per feed instead of 40,
# as E-20261113-lgb-more-feeds did for item-stats. cf1 covers 340 train shards (tools/build_covis.py --train-files 340).
data = dict(train_files=340, neg_per_feed=12)
