_base_ = ["../E-20261202-solo-ft-fast256/config.py"]

experiment = dict(
    id="E-20261203-solo-ft-fast256-s43",
    hypothesis="H-083",
    owner="k0luchiy",
    seed=43,
    baseline="E-20261202-solo-ft-fast256",
)

# Second seed of the calibrated fast Solo finetune: ensemble diversity at the same 2.2h cost.
checkpoint = dict(save_every=2500, keep_last=2, save_best=True)
