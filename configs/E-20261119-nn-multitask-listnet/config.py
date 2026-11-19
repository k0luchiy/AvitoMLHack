_base_ = ["../_base_/data.py"]

experiment = dict(
    id="E-20261119-nn-multitask-listnet",
    hypothesis="H-043",
    owner="k0luchiy",
    seed=42,
    baseline="",
)

nn = dict(
    width=128, layers=2, heads=4, dropout=0.1, candidate_attention=True,
    loss="listwise_softmax", multitask=True, prob_weight=0.1,
    lr=1e-3, weight_decay=1e-4, warmup=50, max_steps=600, eval_every=200,
    batch_feeds=32, eval_batch_feeds=64, neg_per_feed=0, train_files=8,
    workers=2, device="cpu", amp=False,
)

hooks = [dict(type="logger"), dict(type="early_stopping", patience=5)]
