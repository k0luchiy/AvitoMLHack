_base_ = ["../E-20261130-stage2-decoupled-lambda/config.py"]

experiment = dict(
    id="E-20261130-stage2-all-diverse",
    hypothesis="H-076",
    owner="k0luchiy",
    seed=42,
    baseline="E-20261130-blend-all-diverse",
)

cv = dict(folds=5, seed=0, with_train=False, init_from="E-20261130-blend-all-diverse")
