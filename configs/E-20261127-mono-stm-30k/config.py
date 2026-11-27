_base_ = ["../E-20261125-mono-stm/config.py"]

experiment = dict(
    id="E-20261127-mono-stm-30k",
    hypothesis="H-058",
    owner="k0luchiy",
    seed=42,
    baseline="E-20261125-mono-stm",
)

# 5k run: 0.36302, best at the LAST step; the encoder was budget-limited.
# 30k is the final budget for the STM control and the astrocyte run.
nn = dict(max_steps=30000, eval_every=5000)
