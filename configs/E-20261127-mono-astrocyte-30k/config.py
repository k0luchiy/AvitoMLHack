_base_ = ["../E-20261125-mono-astrocyte/config.py"]

experiment = dict(
    id="E-20261127-mono-astrocyte-30k",
    hypothesis="H-058",
    owner="k0luchiy",
    seed=42,
    baseline="E-20261127-mono-stm-30k",
)

# Same astrocyte model as the 5k run (0.36316, best at the LAST step), now at the 30k final budget.
nn = dict(max_steps=30000, eval_every=5000)
