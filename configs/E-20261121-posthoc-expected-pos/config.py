_base_ = ["../E-20261116-lgb-item-stats-40/config.py", "../_base_/posthoc.py"]

experiment = dict(
    id="E-20261121-posthoc-expected-pos",
    hypothesis="H-054",
    owner="k0luchiy",
    seed=42,
    baseline="E-20261116-blend-40-2",
)

# H-054: route feeds by expected number of positives (sum of OOF P(y=1)).
# Only the router variant is tested here; adding expected_pos as a train feature is future work.
posthoc_router = dict(
    base_run="E-20261116-blend-40-2",
    stage2_run="E-20261116-cv-stage2-blend40",
    relevance_run="E-20261119-lgb-relevance",
    modes=["expected_pos"],
    primary_mode="expected_pos",
    threshold_grid=[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.75, 1.0, 1.25, 1.5],
    folds=5,
)
