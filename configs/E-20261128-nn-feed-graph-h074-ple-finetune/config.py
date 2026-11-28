_base_ = ["../E-20261128-nn-feed-graph-h074-finetune/config.py"]

experiment = dict(
    id="E-20261128-nn-feed-graph-h074-ple-finetune",
    hypothesis="H-074",
    owner="k0luchiy",
    seed=42,
    baseline="E-20261128-nn-feed-graph-h074-finetune",
)

# Phase 2 of the PLE-enabled H-074 chain: initialise the 256/4/8 backbone from the PLE pretrain
# and finetune with the tabular branch + in-feed PLE on 17-19.09.
nn = dict(
    use_numeric_ple=True,
    eval_batch_feeds=64,
    init_weights="E-20261128-nn-feed-graph-h074-ple-pretrain",
    lr=3e-4,
    max_steps=300000,
    eval_every=25000,
)

hooks = [
    dict(type="logger"),
    dict(type="early_stopping", patience=8),
    dict(type="mlflow"),
]
