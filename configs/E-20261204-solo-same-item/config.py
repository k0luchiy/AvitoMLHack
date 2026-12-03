_base_ = ["../E-20261204-solo-same-item-shuffle/config.py"]

experiment = dict(
    id="E-20261204-solo-same-item",
    hypothesis="H-091",
    owner="k0luchiy",
    seed=42,
    baseline="E-20261204-solo-same-item-shuffle",
)

auxiliary = dict(pair_mode="same_item")
