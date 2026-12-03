_base_ = ["../E-20261204-solo-revisit-pre/config.py"]

experiment = dict(
    id="E-20261204-solo-revisit-pre-shuffle",
    hypothesis="H-088",
    owner="k0luchiy",
    seed=42,
    baseline="E-20261204-solo-revisit-pre",
)

auxiliary = dict(label_shuffle="within_category")
