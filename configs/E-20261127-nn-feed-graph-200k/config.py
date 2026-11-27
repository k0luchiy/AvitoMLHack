_base_ = ["../E-20261127-nn-feed-graph-100k/config.py"]

experiment = dict(
    id="E-20261127-nn-feed-graph-200k",
    hypothesis="H-065",
    owner="k0luchiy",
    seed=42,
    baseline="E-20261127-nn-feed-graph-100k",
)

# 100k: 0.37867, best at the LAST step; the curve is still rising.
nn = dict(max_steps=200000, eval_every=20000)
