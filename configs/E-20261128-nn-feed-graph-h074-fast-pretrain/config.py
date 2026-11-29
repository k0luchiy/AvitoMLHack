_base_ = ["../E-20261128-nn-feed-graph-h074-pretrain/config.py"]

experiment = dict(
    id="E-20261128-nn-feed-graph-h074-fast-pretrain",
    hypothesis="H-074",
    owner="k0luchiy",
    seed=42,
    baseline="E-20261128-nn-feed-graph-h074-pretrain",
)

# H-074 phase 1 with the GPU-fast graph: typed_edge_bias is off (it was ~100x slower on A100),
# PLE stays on after the O(N log N) rank fix. Same 06-16.09 window, no tabular branch.
nn = dict(
    typed_edge_bias=False,
    modern_block=True,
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
