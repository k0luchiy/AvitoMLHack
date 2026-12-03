_base_ = ["../_base_/data.py"]

experiment = dict(
    id="E-20261203-solo-error-cos",
    hypothesis="H-087",
    owner="MonoBear123",
    seed=42,
    baseline="E-20261130-stage2-all-diverse",
)

residual = dict(
    solo_run="E-20261129-solo-pretrain",
    stage2_run="E-20261130-stage2-all-diverse",
    train_from="2026-09-17",
    train_until="2026-09-20",
    min_feed_size=101,
    max_feed_size=300,
    top_history=8,
    positive_min_rank=31,
    negatives_per_positive=4,
    fold_count=5,
    fold_seed=0,
    use_recency=False,
    secondary_run=None,
    residual_weight=0.10,
)
