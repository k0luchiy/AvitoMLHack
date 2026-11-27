_base_ = ["../E-20261125-mono-stm/config.py"]

experiment = dict(
    id="E-20261127-mono-stm-10k",
    hypothesis="H-058",
    owner="k0luchiy",
    seed=42,
    baseline="E-20261125-mono-stm",
)

# 5k run: 0.36302, best at the LAST step; the encoder was budget-limited.
# 10k is the same STM model with a larger budget, so astrocyte can be compared fairly.
nn = dict(max_steps=10000, eval_every=2500)
