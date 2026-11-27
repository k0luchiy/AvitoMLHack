_base_ = ["../E-20261128-nn-feed-graph-v2-rich/config.py"]

experiment = dict(
    id="E-20261128-nn-feed-graph-v2-hstu",
    hypothesis="H-073",
    owner="k0luchiy",
    seed=42,
    baseline="E-20261128-nn-feed-graph-v2-rich",
)

# Step D (after Step B stabilises): test stable HSTU pointwise attention vs softmax on 101-300 feeds.
nn = dict(pointwise="hstu")
