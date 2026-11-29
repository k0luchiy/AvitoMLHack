_base_ = ["../E-20261128-nn-feed-graph-v2-rich/config.py"]

experiment = dict(
    id="E-20261128-nn-feed-graph-v2-rich-ple",
    hypothesis="H-073",
    owner="k0luchiy",
    seed=42,
    baseline="E-20261128-nn-feed-graph-v2-rich",
)

# PLE re-enabled after the O(N log N) rank fix in components.py (_relative_feed_features +
# _category_gap_features) and solo_transformer.py (_feed_dm_rk). Tests: tests/test_components.py.
# Same otherwise as v2-rich (typed_edge_bias + modern_block + collab_row_dropout), with the
# stabilizers the fix spec asks for: lr=5e-4 (QK-Norm path) and patience 8 for the EMA curve.
nn = dict(
    use_numeric_ple=True,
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
