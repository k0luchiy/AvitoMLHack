_base_ = ["../E-20261203-solo-error-recency/config.py"]

experiment = dict(
    id="E-20261203-solo-error-recency-rank-gap",
    hypothesis="H-087",
    owner="MonoBear123",
    seed=42,
    baseline="E-20261203-solo-error-recency",
)

residual = dict(secondary_run="E-20261203-lgb-error-teacher")
