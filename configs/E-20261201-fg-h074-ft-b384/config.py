_base_ = ["../E-20261128-nn-feed-graph-h074-fast-finetune/config.py"]

experiment = dict(
    id="E-20261201-fg-h074-ft-b384",
    hypothesis="H-083",
    owner="k0luchiy",
    seed=42,
    baseline="E-20261128-nn-feed-graph-h074-fast-finetune",
)

# Large-batch variant of the 60k@64 graph finetune: same feeds seen (10k x 384 = 60k x 64),
# LR scaled by sqrt(384/64) = 2.45, warmup and eval grid scaled down with the step count.
checkpoint = dict(save_every=1500, keep_last=2, save_best=True)

nn = dict(
    batch_feeds=384,
    max_steps=10000,
    eval_every=1650,
    warmup=500,
    lr=7.3e-4,
)
