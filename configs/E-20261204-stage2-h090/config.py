_base_ = ["../E-20261130-stage2-all-diverse/config.py"]

experiment = dict(
    id="E-20261204-stage2-h090",
    hypothesis="H-090",
    owner="k0luchiy",
    seed=42,
    baseline="E-20261130-stage2-all-diverse",
)

cv = dict(init_from="E-20261204-blend-h090")

validation = dict(
    baseline_run="E-20261130-stage2-all-diverse",
    candidate_runs=["E-20261204-stage2-h090"],
    public_feed_counts=[1427, 1943, 1779, 3431],
    aged_pred_name="val_aged.parquet",
    min_delta=0.002,
    bootstrap_samples=2000,
    seed=42,
)
