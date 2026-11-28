_base_ = ["../E-20261128-nn-feed-graph-h074-pretrain/config.py"]

experiment = dict(
    id="E-20261128-nn-feed-graph-h074-ple-pretrain",
    hypothesis="H-074",
    owner="k0luchiy",
    seed=42,
    baseline="E-20261128-nn-feed-graph-h074-pretrain",
)

# Same two-phase pretrain as H-074, with in-feed PLE re-enabled after the O(N log N) rank fix.
# Pretrain has no tabular branch, so PLE is the only way it sees the in-feed numeric block.
nn = dict(
    use_numeric_ple=True,
    eval_batch_feeds=64,
    lr=5e-4,
    max_steps=200000,
    eval_every=25000,
)

hooks = [
    dict(type="logger"),
    dict(type="early_stopping", patience=8),
    dict(type="mlflow"),
]
