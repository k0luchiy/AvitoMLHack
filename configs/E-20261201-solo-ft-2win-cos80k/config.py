_base_ = ["../E-20261201-solo-ft-2win/config.py"]

experiment = dict(
    id="E-20261201-solo-ft-2win-cos80k",
    hypothesis="H-080",
    owner="k0luchiy",
    seed=42,
    baseline="E-20261201-solo-ft-2win",
)

# Two windows + the fast cosine from cos60k: 80k keeps the schedule short enough for the
# observed early optimum while still giving the larger windowed data a fair budget.
checkpoint = dict(save_every=10000, keep_last=2, save_best=True)

nn = dict(
    max_steps=80000,
    eval_every=10000,
)
