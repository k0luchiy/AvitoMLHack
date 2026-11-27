_base_ = ["../E-20261127-nn-feed-graph-500k/config.py"]

experiment = dict(
    id="E-20261128-nn-feed-graph-v2-tabnorm",
    hypothesis="H-073",
    owner="k0luchiy",
    seed=42,
    baseline="E-20261127-nn-feed-graph-500k",
)

# One factor only: signed log1p + explicit missing mask + zero-init MLP for the tabular
# branch. Width/layers/pointwise are unchanged, so the 500k result is a clean control.
nn = dict(tabular_norm="log1p", max_steps=300000, eval_every=25000)
