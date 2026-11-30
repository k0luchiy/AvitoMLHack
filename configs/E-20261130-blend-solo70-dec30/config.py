_base_ = ["../E-20261130-blend-decoupled-lambda/config.py"]

experiment = dict(
    id="E-20261130-blend-solo70-dec30",
    hypothesis="H-076",
    owner="k0luchiy",
    seed=42,
    baseline="E-20261130-solo-finetune-v2",
)

# Weights fixed a priori before evaluation; no val tuning.
blend = dict(
    members=[
        "E-20261130-solo-finetune-v2",
        "E-20261130-blend-decoupled-lambda",
    ],
    weights=[0.7, 0.3],
)
