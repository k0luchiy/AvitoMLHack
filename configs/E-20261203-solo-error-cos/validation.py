validation = dict(
    baseline_run="E-20261130-stage2-all-diverse",
    candidate_runs=[
        "E-20261203-solo-error-cos",
        "E-20261203-solo-error-recency",
        "E-20261203-solo-error-cos-rank-gap",
        "E-20261203-solo-error-recency-rank-gap",
    ],
    public_feed_counts=[1427, 1943, 1779, 3431],
    aged_pred_name="val_aged.parquet",
    min_delta=0.002,
    bootstrap_samples=2000,
    seed=42,
)
