_base_ = ["../E-20261204-solo-same-item-plain/config.py"]

experiment = dict(
    id="E-20261204-solo-same-item-shuffle",
    hypothesis="H-091",
    owner="k0luchiy",
    seed=42,
    baseline="E-20261204-solo-same-item-plain",
)

auxiliary = dict(
    task="same_item_pairwise",
    pair_mode="shuffled_item",
    loss_weight=0.1,
    pair_seed=42,
    shards_per_pool=64,
    train_from="2026-09-17",
    timezone="Europe/Moscow",
    position_bin_width=10,
    feed_size_upper_bounds=[20, 50, 100, 300],
    popularity_bucket_base=2,
    max_pairs_per_positive=1,
    max_pairs_per_item=8,
    score_normalization="feed_zscore",
    score_std_floor=1e-6,
)
