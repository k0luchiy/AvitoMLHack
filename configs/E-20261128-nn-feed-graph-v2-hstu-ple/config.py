_base_ = ["../E-20261128-nn-feed-graph-v2-rich-ple/config.py"]

experiment = dict(
    id="E-20261128-nn-feed-graph-v2-hstu-ple",
    hypothesis="H-073",
    owner="k0luchiy",
    seed=42,
    baseline="E-20261128-nn-feed-graph-v2-rich-ple",
)

# HSTU pointwise attention on top of the PLE-enabled v2-rich config, for 101-300 feeds.
nn = dict(
    pointwise="hstu",
)
