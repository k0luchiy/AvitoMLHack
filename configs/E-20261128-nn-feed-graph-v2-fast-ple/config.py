_base_ = ["../E-20261128-nn-feed-graph-v2-rich/config.py"]

experiment = dict(
    id="E-20261128-nn-feed-graph-v2-fast-ple",
    hypothesis="H-073",
    owner="k0luchiy",
    seed=42,
    baseline="E-20261128-nn-feed-graph-v2-fixes",
)

# Same as v2-rich (modern_block + collab_row_dropout + PLE) but typed_edge_bias is OFF:
# an A100 microbenchmark showed 1482 ms/step at B=8,L=557 with typed edge biases vs
# 10.6 ms without (see configs/E-20261128-nn-feed-graph-v2-rich/README.md). The bias path
# materialises [B, L, L, heads] int64 gathers + scatter-add, which is pathological on GPU.
nn = dict(
    typed_edge_bias=False,
    modern_block=True,
    use_numeric_ple=True,
    collab_row_dropout=0.2,
    eval_batch_feeds=64,
    lr=5e-4,
    max_steps=350000,
    eval_every=10000,
)

hooks = [
    dict(type="logger"),
    dict(type="early_stopping", patience=8),
    dict(type="mlflow"),
]
