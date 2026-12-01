_base_ = ["../E-20261130-solo-finetune-v2/config.py"]

experiment = dict(
    id="E-20261201-solo-ft-b512",
    hypothesis="H-083",
    owner="k0luchiy",
    seed=42,
    baseline="E-20261130-solo-finetune-v2",
)

# Large-batch variant of the 200k@64 Solo finetune: same feeds seen (25k x 512 = 200k x 64),
# LR scaled by sqrt(512/64) = 2.83, warmup and the eval grid scaled down with the step count.
checkpoint = dict(save_every=2500, keep_last=2, save_best=True)

nn = dict(
    batch_feeds=512,
    max_steps=25000,
    eval_every=1250,
    warmup=500,
    lr=8.5e-4,
)
