_base_ = ["../E-20261128-nn-feed-graph-v2-rich/config.py"]

experiment = dict(
    id="E-20261128-nn-feed-graph-h074-finetune",
    hypothesis="H-074",
    owner="k0luchiy",
    seed=42,
    baseline="E-20261128-nn-feed-graph-v2-rich",
)

# Step C phase 2 (H-074): finetune 256/4/8 backbone on 17-19.09 with zero-init TabularEncoder
# (strict=False). If gd1 passes the cluster gate, override data.extra_feature_versions=["cf1", "gd1"]
# and nn.tabular_columns with GD1_COLUMNS in a follow-up config.
nn = dict(
    width=256,
    layers=4,
    heads=8,
    lr=3e-4,
    weight_decay=0.01,
    warmup=1000,
    init_weights="E-20261128-nn-feed-graph-h074-pretrain",
    max_steps=300000,
    eval_every=25000,
)
