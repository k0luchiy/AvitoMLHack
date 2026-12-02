"""Fast 4x-batch screening defaults for transformer rankers (Solo / Decoupled / FeedGraph).

List this base **after** the experiment config: later bases win, so `nn_fast` overrides its
batching and schedule parameters. For `k = B_new / B_old = 4`:
  - `batch_feeds`: 4x (default 256 for Solo; override to 128 for Decoupled / FeedGraph)
  - `buffer_feeds`: 4 * batch_feeds (length-bucketed pooling)
  - `eval_every`: old / 4 (2500 = 10k old steps, same feeds per eval)
  - `warmup`: old / 4 (500 = 2000 old steps)
  - `ema`: old ** 4 (0.9995 ** 4 = 0.9980 — same decay per feed; without this, early evals
    stay poisoned by untrained zero-init weights)
  - `lr`: scale manually in the experiment config by `sqrt(k) = 2x` (since base LR differs
    between pretrain and finetune).

    _base_ = ["../E-20261130-solo-finetune-v2/config.py", "../_base_/nn_fast.py"]
"""
nn = dict(
    batch_feeds=256,
    buffer_feeds=1024,
    eval_batch_feeds=256,
    eval_every=2500,
    warmup=500,
    ema=0.9980,
)
