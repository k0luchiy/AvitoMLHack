_base_ = ["../E-20261202-solo-pre-fast256/config.py"]

experiment = dict(
    id="E-20261204-solo-f123-pre",
    hypothesis="H-090",
    owner="k0luchiy",
    seed=42,
    baseline="E-20261204-solo-f123-pre-control",
)

nn = dict(
    max_steps=2500,
)

hooks = [dict(type="logger"), dict(type="mlflow")]

auxiliary = dict(
    task="masked_f123",
    fields=["f1", "f2", "f3"],
    feed_mask_probability=0.25,
    target="within_feed_percentile",
    loss="mse",
    loss_weight=0.1,
    holdout=dict(unit="user_id", fraction=0.1, seed=42),
)
