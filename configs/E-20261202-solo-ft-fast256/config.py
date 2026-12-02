_base_ = [
    "../E-20261130-solo-finetune-v2/config.py",
    "../_base_/nn_fast.py",
]

experiment = dict(
    id="E-20261202-solo-ft-fast256",
    hypothesis="H-083",
    owner="k0luchiy",
    seed=42,
    baseline="E-20261130-solo-finetune-v2",
)

# Calibration baseline for the 4x-fast regime (B=256, per-feed attention_budget, EMA^4):
# 15k x 256 = 60k x 64 feeds (exact match to solo-ft-cos60k), lr = 3e-4 * sqrt(4) = 6e-4,
# ema = 0.9995^4 = 0.9980 so EMA decays at the exact same rate per feed.
checkpoint = dict(save_every=2500, keep_last=2, save_best=True)

nn = dict(
    max_steps=15000,
    lr=6e-4,
)
