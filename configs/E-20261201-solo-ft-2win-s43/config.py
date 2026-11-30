_base_ = ["../E-20261201-solo-ft-2win/config.py"]

experiment = dict(
    id="E-20261201-solo-ft-2win-s43",
    hypothesis="H-080",
    owner="k0luchiy",
    seed=43,
    baseline="E-20261201-solo-ft-2win",
)

# Second seed of the 2-window finetune at the 80k budget: seed averaging inside Solo is
# the cheapest variance reduction for the final ensemble.
checkpoint = dict(save_every=10000, keep_last=2, save_best=True)

nn = dict(
    max_steps=80000,
    eval_every=10000,
)
