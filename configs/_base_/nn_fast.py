"""Fast-screening defaults for full-feed neural rankers (Solo / Decoupled / FeedGraph).

`attention_budget` now caps the padded attention matrix of a single feed, so a normal batch of
`batch_feeds` feeds stays one GPU batch instead of being split into 4-8 microbatches. `buffer_feeds`
sorts a 4x pool of feeds by history/candidate length before slicing, so similarly sized feeds share
a padded batch and less compute is wasted on padding.

    _base_ = ["../E-20261130-solo-finetune-v2/config.py", "../_base_/nn_fast.py"]

List this base **after** the experiment config: later bases win, so nn_fast overrides its
nn values. New architecture screens should also use a 40k-step budget (see docs/fast-experiments.md).
"""
nn = dict(
    batch_feeds=64,
    buffer_feeds=256,
    eval_batch_feeds=256,
    eval_every=5000,
)
