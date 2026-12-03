_base_ = ["../E-20261202-solo-ft-fast256/config.py"]

experiment = dict(
    id="E-20261204-solo-f123-ft-control",
    hypothesis="H-090",
    owner="k0luchiy",
    seed=42,
    baseline="",
)

nn = dict(init_weights="E-20261204-solo-f123-pre-control")
