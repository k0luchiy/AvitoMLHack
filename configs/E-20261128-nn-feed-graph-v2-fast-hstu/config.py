_base_ = ["../E-20261128-nn-feed-graph-v2-fast-ple/config.py"]

experiment = dict(
    id="E-20261128-nn-feed-graph-v2-fast-hstu",
    hypothesis="H-073",
    owner="k0luchiy",
    seed=42,
    baseline="E-20261128-nn-feed-graph-v2-fast-ple",
)

# HSTU pointwise attention on the fast PLE graph (typed edge bias disabled).
nn = dict(
    pointwise="hstu",
)
