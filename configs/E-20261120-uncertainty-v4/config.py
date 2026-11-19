_base_ = ["../E-20261116-lgb-item-stats-40/config.py"]

experiment = dict(
    id="E-20261120-uncertainty-v4",
    hypothesis="H-044",  # id from HYPOTHESES.md
    owner="k0luchiy",
    seed=42,
    baseline="E-20261116-blend-40-2",    # experiment id to compare with (paired bootstrap on val)
)

uncertainty_v4 = dict(
    base_run="E-20261116-blend-40-2",
    stage2_run="E-20261116-cv-stage2-blend40",
    risk_run="E-20261119-expected-loss-risk",
    folds=5,
    bin_width=0.05,
    topk=30,
    beta_grid=[-1.0, -0.5, -0.2, 0.0, 0.2, 0.5, 1.0],
    lambda_grid=[0.0, 0.05, 0.1, 0.2, 0.3, 0.5, 1.0],
    seed=0,
)
