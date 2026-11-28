_base_ = ["../E-20261129-solo-gate2/config.py"]

experiment = dict(
    id="E-20261129-solo-pretrain",
    hypothesis="H-078",
    owner="k0luchiy",
    seed=42,
    baseline="E-20261129-solo-gate2",
)

# Phase 1: Content backbone pretrain on 2.39M feeds (< 2026-09-17) without tabular/cf1/item_stats.
# Inherits loss/hybrid_hstu from gate2; switch base to gate1 if gate1 wins the ablation.
data = dict(
    train_from=None,
    train_until="2026-09-17",
    item_stats=False,
    extra_feature_versions=[],
)

nn = dict(
    use_tabular=False,
    tabular_columns=None,
    modality_dropout=0.25,
    modality_dropout_end=0.0,
    modality_dropout_decay_frac=0.5,
    lr=6e-4,
    max_steps=200000,
    eval_every=10000,
    save_every=10000,
)
