_base_ = ["../E-20261203-decv2-w192-pre-screen/config.py"]

experiment = dict(
    id="E-20261203-decv2-w256-pre-screen",
    hypothesis="H-081",
    owner="k0luchiy",
    seed=42,
    baseline="E-20261203-decv2-w192-pre-screen",
)

nn = dict(width=256, heads=8)
