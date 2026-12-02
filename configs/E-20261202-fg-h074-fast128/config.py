_base_ = [
    "../E-20261128-nn-feed-graph-h074-fast-finetune/config.py",
    "../_base_/nn_fast.py",
]

experiment = dict(
    id="E-20261202-fg-h074-fast128",
    hypothesis="H-083",
    owner="k0luchiy",
    seed=42,
    baseline="E-20261128-nn-feed-graph-h074-fast-finetune",
)

# Fast 4x-batch calibration baseline for FeedGraph H-074 (B=32 -> 128, k=4; avoids the
# quadratic mask slowdown seen at B=384): 15k x 128 = 60k x 32 feeds, lr = 6e-4, ema = 0.9980.
checkpoint = dict(save_every=2500, keep_last=2, save_best=True)

nn = dict(
    batch_feeds=128,
    buffer_feeds=512,
    eval_batch_feeds=128,
    max_steps=15000,
    warmup=250,
    lr=6e-4,
)
