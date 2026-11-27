from avito_rank.training.nn import MONO_TABULAR_COLUMNS as _MONO_TABULAR_COLUMNS

_base_ = ["../_base_/data.py"]

experiment = dict(
    id="E-20261129-solo-gate1",
    hypothesis="H-078",
    owner="k0luchiy",
    seed=42,
    baseline="E-20261127-nn-feed-graph-500k",
)

# Gate 1 (100k ablation on 17-19.09): SoloTransformerRanker with ListwiseSoftmax & softmax attention.
data = dict(
    train_files=0,
    train_from="2026-09-17",
    item_stats=True,
    item_stats_until="2026-09-15",
    extra_feature_versions=["cf1"],
)

nn = dict(
    arch="solo_transformer",
    width=256,
    heads=8,
    dropout=0.1,
    enc_layers=2,
    cross_layers=2,
    set_layers=3,
    num_intents=12,
    pair_metrics=4,
    pair_proj_dim=48,
    pair_gates=4,
    hybrid_hstu=False,
    candidate_attention=True,
    use_numeric_ple=True,
    loss="listwise_softmax",
    use_tabular=True,
    tabular_columns=list(_MONO_TABULAR_COLUMNS),
    cf_dropout=0.35,
    it_dropout=0.20,
    gd1_dropout=0.25,
    empty_hist_prob=0.04,
    hist_event_dropout=0.10,
    aux_content_weight=0.2,
    backbone_lr_mult=1.0,
    lr=5e-4,
    weight_decay=0.05,
    warmup=2000,
    batch_feeds=64,
    eval_batch_feeds=64,
    attention_budget=2_000_000,
    train_cap_t1=105,
    max_steps=200000,
    eval_every=10000,
    ema=0.9995,
    betas=(0.9, 0.98),
    neg_per_feed=0,
    train_files=0,
    workers=6,
    prefetch_factor=2,
    device="cuda",
    amp=True,
    grad_clip=1.0,
)

hooks = [
    dict(type="logger"),
    dict(type="early_stopping", patience=5),
    dict(type="mlflow"),
]
