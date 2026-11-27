_base_ = ["../E-20261127-nn-feed-graph-100k/config.py"]

experiment = dict(
    id="E-20261127-nn-feed-graph-500k",
    hypothesis="H-065",
    owner="k0luchiy",
    seed=42,
    baseline="E-20261127-nn-feed-graph-100k",
)

# 100k: 0.37867, best at the LAST step. 500k is the final scale check.
nn = dict(max_steps=500000, eval_every=25000)
