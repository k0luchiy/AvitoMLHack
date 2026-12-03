_base_ = ["../E-20261204-solo-f123-pre/config.py"]

experiment = dict(
    id="E-20261204-solo-f123-pre-control",
    hypothesis="H-090",
    owner="k0luchiy",
    seed=42,
    baseline="",
)

# Preserve the same masked batches and update schedule.
auxiliary = dict(loss_weight=0.0)
