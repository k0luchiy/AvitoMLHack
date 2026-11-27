_base_ = ["../E-20261128-nn-feed-graph-v2-rich/config.py"]

experiment = dict(
    id="E-20261128-nn-feed-graph-v2-hstu",
    hypothesis="H-073",
    owner="k0luchiy",
    seed=42,
    baseline="E-20261128-nn-feed-graph-v2-rich",
)

# Step D (after Step B stabilises): test stable HSTU pointwise attention vs softmax on 101-300 feeds.
nn = dict(
    pointwise="hstu",
    train_files=0,
    workers=6,
    attention_budget=1_800_000,
    max_steps=350000,
    eval_every=10000,
)
