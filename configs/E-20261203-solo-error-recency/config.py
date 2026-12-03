_base_ = ["../E-20261203-solo-error-cos/config.py"]

experiment = dict(
    id="E-20261203-solo-error-recency",
    hypothesis="H-087",
    owner="MonoBear123",
    seed=42,
    baseline="E-20261130-stage2-all-diverse",
)

residual = dict(use_recency=True)
