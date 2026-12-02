_base_ = [
    "../E-20261129-solo-pretrain/config.py",
    "../_base_/nn_fast.py",
]

experiment = dict(
    id="E-20261202-solo-pre-fast256",
    hypothesis="H-083",
    owner="k0luchiy",
    seed=42,
    baseline="E-20261129-solo-pretrain",
)

# Fast content-only backbone screening baseline on 06-16.09 (no item_stats/cf1):
# 12.5k x 256 = 50k x 64 feeds (comparable to solo-pretrain @50k = 0.38065),
# lr = 6e-4 * sqrt(4) = 1.2e-3, ema = 0.9980.
checkpoint = dict(save_every=2500, keep_last=2, save_best=True)

nn = dict(
    max_steps=12500,
    lr=1.2e-3,
    save_every=2500,
)
