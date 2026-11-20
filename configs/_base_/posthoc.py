# Post-hoc routing between two existing val-prediction runs (H-053/H-054).
# No training: thresholds are cross-fitted on user folds of val.
posthoc_router = dict(
    base_run=None,           # experiment id whose val_pred.parquet is the base score
    stage2_run=None,         # experiment id whose val_pred.parquet is the stage2 score
    relevance_run=None,      # experiment id with calibrated P(y=1) val predictions (H-054)
    modes=["disagreement", "disagreement_large", "expected_pos"],
    primary_mode="disagreement",  # mode used as the experiment headline result
    threshold_grid=[0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5],
    topk=30,                 # k for disagreement routing (H-053)
    folds=5,                 # user folds for cross-fitting thresholds
    seed=0,
    large_threshold=100,     # feed size for the disagreement_large segment
)
