_base_ = ["../E-20261128-nn-feed-graph-h074-finetune/config.py"]

experiment = dict(
    id="E-20261128-nn-feed-graph-h074-fast-finetune",
    hypothesis="H-074",
    owner="k0luchiy",
    seed=42,
    baseline="E-20261128-nn-feed-graph-v2-fast-ple",
)

# H-074 phase 2 on the fast graph: init from the fast PLE pretrain, typed_edge_bias off,
# PLE on, tabular branch on 17-19.09.
nn = dict(
    typed_edge_bias=False,
    modern_block=True,
    use_numeric_ple=True,
    eval_batch_feeds=64,
    init_weights="E-20261128-nn-feed-graph-h074-fast-pretrain",
    lr=3e-4,
    max_steps=300000,
    eval_every=25000,
)

hooks = [
    dict(type="logger"),
    dict(type="early_stopping", patience=8),
    dict(type="mlflow"),
]
