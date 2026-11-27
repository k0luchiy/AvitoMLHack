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
    use_numeric_ple=True,
    collab_row_dropout=0.2,
)
