_base_ = ["../E-20261202-solo-ft-fast256/config.py"]

experiment = dict(
    id="E-20261203-solo-ft-v3",
    hypothesis="H-078",
    owner="k0luchiy",
    seed=42,
    baseline="E-20261202-solo-ft-fast256",
)

checkpoint = dict(save_every=2500, keep_last=2, save_best=True)

nn = dict(
    train_files=512,
    empty_hist_prob=0.0,
    hist_event_dropout=0.0,
    nonzero_cf_coverage=True,
    mask_cf_on_empty_hist=True,
    hstu_min_denom=1.0,
)
