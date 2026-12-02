_base_ = ["../E-20261129-decoupled-pretrain/config.py"]

experiment = dict(
    id="E-20261203-decv2-w192-pre-screen",
    hypothesis="H-081",
    owner="k0luchiy",
    seed=42,
    baseline="E-20261129-decoupled-pretrain",
)

checkpoint = dict(save_every=2500, keep_last=2, save_best=True)

nn = dict(
    arch="decoupled",
    width=192,
    heads=6,
    enc_layers=2,
    cross_layers=2,
    set_layers=2,
    disentangled_tabular=True,
    use_tabular=False,
    loss="listwise_lambda_ndcg",
    modality_dropout=0.25,
    modality_dropout_end=0.0,
    modality_dropout_decay_frac=0.5,
    train_files=512,
    batch_feeds=128,
    buffer_feeds=512,
    ema=0.9980,
    lr=1.0e-3,
    warmup=500,
    max_steps=25000,
    eval_every=2500,
)

hooks = [dict(type="logger"), dict(type="mlflow")]
