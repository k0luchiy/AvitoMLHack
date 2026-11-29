_base_ = ["../E-20261129-solo-finetune/config.py"]

experiment = dict(
    id="E-20261130-solo-finetune-v2",
    hypothesis="H-078",
    owner="k0luchiy",
    seed=42,
    baseline="E-20261129-solo-gate2",
)

# H-078 phase 2: init the Solo backbone from the finished content pretrain
# (0.38498 @190k) and finetune the tabular head on 17-19.09. Gate2 was the
# better one-phase gate (0.38418 vs 0.38384), so inherit its config.
checkpoint = dict(save_every=10000, keep_last=2, save_best=True)

nn = dict(
    max_steps=200000,
    eval_every=10000,
)

hooks = [
    dict(type="logger"),
    dict(type="early_stopping", patience=8),
    dict(type="mlflow"),
]
