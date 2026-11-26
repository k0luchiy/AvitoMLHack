_base_ = ["../E-20261114-nn-history/config.py"]

experiment = dict(
    id="E-20261126-nn-moddrop-p25",
    hypothesis="H-071",
    owner="antigravity",
    seed=42,
    baseline="E-20261126-next-item-gpu-control",
)

# Step 1A: 1-to-1 ablation against E-20261126-next-item-gpu-control (run with AVITO_DATA_DIR=/tmp/avito-next-item-data/control).
nn = dict(
    width=32,
    layers=1,
    heads=4,
    dropout=0.0,
    modality_dropout=0.25,
    warmup=8,
    max_steps=192,
    eval_every=48,
    batch_feeds=16,
    eval_batch_feeds=16,
    workers=0,
    neg_per_feed=0,
    train_files=2,
    device="cuda",
    amp=False,
)
