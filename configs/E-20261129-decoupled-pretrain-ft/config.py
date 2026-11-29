_base_ = ["../E-20261128-nn-decoupled-v1/config.py"]

experiment = dict(
    id="E-20261129-decoupled-pretrain-ft",
    hypothesis="H-077",
    owner="k0luchiy",
    seed=42,
    baseline="E-20261128-nn-decoupled-v1",
)

# Phase 2 of H-077 v2: init the 192-width Decoupled backbone from the 06–16.09 pretrain,
# then finetune the tabular/PLE head on 17–19.09 with a 0.2x backbone LR.
checkpoint = dict(save_every=10000, keep_last=2, save_best=True)

nn = dict(
    init_weights="E-20261129-decoupled-pretrain",
    backbone_lr_mult=0.2,
    lr=3e-4,
    max_steps=200000,
    eval_every=10000,
)

hooks = [
    dict(type="logger"),
    dict(type="early_stopping", patience=8),
    dict(type="mlflow"),
]
