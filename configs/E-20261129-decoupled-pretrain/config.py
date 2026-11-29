_base_ = ["../E-20261128-nn-decoupled-v1/config.py"]

experiment = dict(
    id="E-20261129-decoupled-pretrain",
    hypothesis="H-077",
    owner="k0luchiy",
    seed=42,
    baseline="E-20261128-nn-decoupled-v1",
)

# Phase 1 (H-077 v2): content-only pretrain on the 2.39M feeds of 06–16.09, exactly as in
# H-074 but for the orthogonal DecoupledTransformerRanker. No tabular/cf1/item_stats.
data = dict(
    train_from=None,
    train_until="2026-09-17",
    item_stats=False,
    extra_feature_versions=[],
)

checkpoint = dict(save_every=10000, keep_last=2, save_best=True)

nn = dict(
    use_tabular=False,
    tabular_columns=None,
    collab_row_dropout=0.0,
    lr=5e-4,
    max_steps=200000,
    eval_every=10000,
)

hooks = [
    dict(type="logger"),
    dict(type="early_stopping", patience=8),
    dict(type="mlflow"),
]
