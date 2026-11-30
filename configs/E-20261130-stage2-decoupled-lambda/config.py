_base_ = ["../E-20261129-stage2-h074-fastple/config.py"]

experiment = dict(
    id="E-20261130-stage2-decoupled-lambda",
    hypothesis="H-076",
    owner="k0luchiy",
    seed=42,
    baseline="E-20261130-blend-decoupled-lambda",
)

cv = dict(folds=5, seed=0, with_train=False, init_from="E-20261130-blend-decoupled-lambda")
