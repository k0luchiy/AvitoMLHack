_base_ = ["../E-20261128-nn-feed-graph-v2-fixes/config.py"]

experiment = dict(
    id="E-20261128-nn-feed-graph-v2-rich",
    hypothesis="H-073",
    owner="k0luchiy",
    seed=42,
    baseline="E-20261128-nn-feed-graph-v2-fixes",
)

# Step B: typed edge biases + recency C->H bias + QK-Norm/SwiGLU/SDPA (modern_block)
# + vectorized FP32 PLE-16 in-feed context features (incl. gapcat) + 10-scalar skip
# + collab_row_dropout=0.2 against overfitting / test cold-start.
nn = dict(
    typed_edge_bias=True,
    modern_block=True,
    use_numeric_ple=False,  # in-feed PLE is too slow on GPU; tabular log1p remains
    collab_row_dropout=0.2,
    train_files=0,
    workers=6,
    attention_budget=1_800_000,
    max_steps=350000,
    eval_every=10000,
)
