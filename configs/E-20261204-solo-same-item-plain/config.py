_base_ = ["../E-20261202-solo-ft-fast256/config.py"]

experiment = dict(
    id="E-20261204-solo-same-item-plain",
    hypothesis="H-091",
    owner="k0luchiy",
    seed=42,
    baseline="E-20261202-solo-ft-fast256",
)

hooks = [dict(type="logger"), dict(type="mlflow")]
