from avito_rank.training.nn import MONO_TABULAR_COLUMNS as _MONO_TABULAR_COLUMNS

# Replace this base with the winning full-pretrain config once screening is complete.
# Inherited width and heads currently describe the 256-wide candidate.
_base_ = ["../E-20261203-decv2-w256-pre-screen/config.py"]

experiment = dict(
    id="E-20261203-decv2-ft",
    hypothesis="H-081",
    owner="k0luchiy",
    seed=42,
    baseline="E-20261129-decoupled-lambda-ndcg",
)

data = dict(
    train_until=None,
    train_from="2026-09-17",
    item_stats=True,
    item_stats_until="2026-09-15",
    extra_feature_versions=["cf1"],
)

checkpoint = dict(save_every=2500, keep_last=2, save_best=True, resume_from=None)

nn = dict(
    init_weights="E-20261203-decv2-pre",
    disentangled_tabular=True,
    use_tabular=True,
    tabular_columns=_MONO_TABULAR_COLUMNS,
    nonzero_cf_coverage=True,
    mask_cf_on_empty_hist=True,
    cf_dropout=0.35,
    it_dropout=0.20,
    aux_content_weight=0.2,
    modality_dropout=0.0,
    backbone_lr_mult=0.2,
    lr=6e-4,
    batch_feeds=128,
    buffer_feeds=512,
    ema=0.9980,
    warmup=500,
    max_steps=20000,
    eval_every=2500,
)
