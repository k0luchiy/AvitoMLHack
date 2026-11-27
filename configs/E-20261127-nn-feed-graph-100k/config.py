_base_ = ["../E-20261125-nn-feed-graph-30k/config.py"]

experiment = dict(
    id="E-20261127-nn-feed-graph-100k",
    hypothesis="H-065",
    owner="k0luchiy",
    seed=42,
    baseline="E-20261125-nn-feed-graph-30k",
)

# 30k run: 0.36925, best at the LAST step (30000); the curve did not plateau.
# 100k is the final budget step, not a new architecture.
nn = dict(max_steps=100000, eval_every=10000)
