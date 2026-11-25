_base_ = ["../E-20261114-nn-history/config.py"]

experiment = dict(
    id="E-20261125-mono-raw",
    hypothesis="H-058",  # id from HYPOTHESES.md
    owner="MonoBear123",
    seed=42,
    baseline="E-20261114-nn-history",    # experiment id to compare with (paired bootstrap on val)
)

nn = dict(
    arch="mono_neuromorphic",
    use_neuromorphic=False,
    warmup=500,
    max_steps=5000,
    eval_every=2500,
    batch_feeds=16,
    eval_batch_feeds=16,
)
hooks = [dict(type="logger"), dict(type="mlflow")]
