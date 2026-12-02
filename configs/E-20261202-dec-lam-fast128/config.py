_base_ = [
    "../E-20261129-decoupled-lambda-ndcg/config.py",
    "../_base_/nn_fast.py",
]

experiment = dict(
    id="E-20261202-dec-lam-fast128",
    hypothesis="H-083",
    owner="k0luchiy",
    seed=42,
    baseline="E-20261129-decoupled-lambda-ndcg",
)

# Fast 4x-batch calibration baseline for Decoupled-Lambda (B=32 -> 128, k=4):
# 50k x 128 = 200k x 32 feeds, lr = 5e-4 * sqrt(4) = 1.0e-3, ema = 0.9980.
checkpoint = dict(save_every=2500, keep_last=2, save_best=True)

nn = dict(
    batch_feeds=128,
    buffer_feeds=512,
    max_steps=50000,
    lr=1.0e-3,
)
