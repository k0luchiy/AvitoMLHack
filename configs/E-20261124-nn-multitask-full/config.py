_base_ = ["../E-20261119-nn-multitask-listmle/config.py"]

experiment = dict(
    id="E-20261124-nn-multitask-full",
    hypothesis="H-042",  # ListMLE + BCE probability head
    owner="k0luchiy",
    seed=42,
    baseline="E-20261124-nn-listwise-full",
)

# Full GPU run instead of the 8-shard CPU smoke: ListMLE + P(y=1) head.
nn = dict(
    max_steps=60000, eval_every=2000, batch_feeds=64, eval_batch_feeds=64,
    train_files=0, workers=4, device="cuda", amp=True, warmup=1000,
)
hooks = [dict(type="logger"), dict(type="early_stopping", patience=5), dict(type="mlflow")]
