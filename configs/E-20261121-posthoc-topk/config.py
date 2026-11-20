_base_ = ["../E-20261116-lgb-item-stats-40/config.py", "../_base_/posthoc.py"]

experiment = dict(
    id="E-20261121-posthoc-topk",
    hypothesis="H-053",
    owner="k0luchiy",
    seed=42,
    baseline="E-20261116-blend-40-2",
)

# H-053: suppress top-k candidates where base and stage2 disagree.
# Thresholds are cross-fitted on user folds of val; no training.
posthoc_router = dict(
    base_run="E-20261116-blend-40-2",
    stage2_run="E-20261116-cv-stage2-blend40",
    modes=["disagreement", "disagreement_large"],
    primary_mode="disagreement",
    threshold_grid=[0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5, 2.0],
    topk=30,
    folds=5,
    large_threshold=100,
)
