_base_ = ["../E-20261128-nn-feed-graph-v2-fast-ple/config.py"]

experiment = dict(
    id="E-20261129-fast-ple-typed-events",
    hypothesis="H-073",
    owner="k0luchiy",
    seed=42,
    baseline="E-20261128-nn-feed-graph-v2-fast-ple",
)

# Fast blockwise typed edge bias (no [B,L,L] int64 gather) + event type/source on C->H edges.
# Same PLE/modern/collab/lr as the accepted fast-ple so the comparison is clean.
checkpoint = dict(save_every=10000, keep_last=2, save_best=True)

nn = dict(
    typed_edge_bias=True,
    eval_batch_feeds=64,
    lr=5e-4,
    max_steps=200000,
    eval_every=10000,
)

hooks = [
    dict(type="logger"),
    dict(type="early_stopping", patience=8),
    dict(type="mlflow"),
]
