_base_ = ["../E-20261116-lgb-item-stats-40/config.py"]

experiment = dict(
    id="E-20261121-error-aware-weight",
    hypothesis="H-056",
    owner="k0luchiy",
    seed=42,
    baseline="E-20261116-lgb-item-stats-40",
)

# H-056: OOF base scores on train -> per-feed NDCG loss -> upweight the top-20% hardest feeds.
# OOF uses 5 user-disjoint folds, 100 rounds each; no val labels enter the weights.
data = dict(
    feed_weight="error_aware",
    oof_folds=5,
    oof_rounds=100,
    error_weight_alpha=1.0,
    error_weight_top_q=0.2,
)
