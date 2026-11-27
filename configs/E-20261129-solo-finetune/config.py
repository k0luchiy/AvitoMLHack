from avito_rank.training.nn import MONO_TABULAR_COLUMNS as _MONO_TABULAR_COLUMNS

_base_ = ["../E-20261129-solo-gate2/config.py"]

experiment = dict(
    id="E-20261129-solo-finetune",
    hypothesis="H-078",
    owner="k0luchiy",
    seed=42,
    baseline="E-20261127-nn-feed-graph-500k",
)

# Phase 2: Disentangled finetune on 758k feeds (17-19.09) with differential backbone LR (0.2x).
# If gd1 passes the cluster gate, override extra_feature_versions=["cf1", "gd1"] and append GD1_COLUMNS.
data = dict(
    train_from="2026-09-17",
    train_until=None,
    item_stats=True,
    item_stats_until="2026-09-15",
    extra_feature_versions=["cf1"],
)

nn = dict(
    use_tabular=True,
    tabular_columns=list(_MONO_TABULAR_COLUMNS),
    init_weights="E-20261129-solo-pretrain",
    lr=3e-4,
    backbone_lr_mult=0.2,
    aux_content_weight=0.2,
    modality_dropout=0.0,
    max_steps=200000,
    eval_every=10000,
)

hooks = [
    dict(type="logger"),
    dict(type="early_stopping", patience=6),
    dict(type="mlflow"),
]
