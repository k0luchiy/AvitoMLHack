_base_ = ["../E-20261128-nn-feed-graph-v2-rich/config.py"]

experiment = dict(
    id="E-20261128-nn-feed-graph-h074-pretrain",
    hypothesis="H-074",
    owner="k0luchiy",
    seed=42,
    baseline="E-20261128-nn-feed-graph-v2-rich",
)

# Step C phase 1 (H-074): content+graph backbone pretrain on 2.39M feeds (< 2026-09-17),
# without item_stats / cf1 / tabular branch, scaled to width=256, layers=4, heads=8.
data = dict(
    train_from=None,
    train_until="2026-09-17",
    item_stats=False,
    extra_feature_versions=[],
)

nn = dict(
    width=256,
    layers=4,
    heads=8,
    lr=5e-4,
    weight_decay=0.01,
    warmup=2000,
    use_tabular=False,
    collab_row_dropout=0.0,
    max_steps=200000,
    eval_every=25000,
)
