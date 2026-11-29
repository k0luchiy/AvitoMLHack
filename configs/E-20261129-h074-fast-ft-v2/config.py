_base_ = ["../E-20261128-nn-feed-graph-h074-fast-finetune/config.py"]

experiment = dict(
    id="E-20261129-h074-fast-ft-v2",
    hypothesis="H-074",
    owner="k0luchiy",
    seed=42,
    baseline="E-20261128-nn-feed-graph-h074-fast-finetune",
)

# H-074 v2: the previous finetune peaked at 50k (0.38510) and then degraded because the
# whole 4M backbone and the new tabular head shared lr=3e-4. backbone_lr_mult=0.2 protects
# the pretrained backbone; eval every 10k catches the plateau without a long blind run.
checkpoint = dict(save_every=10000, keep_last=2, save_best=True)

nn = dict(
    backbone_lr_mult=0.2,
    collab_row_dropout=0.3,
    lr=3e-4,
    max_steps=150000,
    eval_every=10000,
)

hooks = [
    dict(type="logger"),
    dict(type="early_stopping", patience=8),
    dict(type="mlflow"),
]
