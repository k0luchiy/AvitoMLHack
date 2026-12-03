_base_ = ["../E-20261202-solo-ft-fast256/config.py"]

experiment = dict(
    id="E-20261204-solo-revisit-ft",
    hypothesis="H-088",
    owner="k0luchiy",
    seed=42,
    baseline="E-20261204-solo-revisit-ft-shuffle",
)

nn = dict(init_weights="E-20261204-solo-revisit-pre")
