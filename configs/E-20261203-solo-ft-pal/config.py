_base_ = ["../E-20261203-solo-ft-v3/config.py"]

experiment = dict(
    id="E-20261203-solo-ft-pal",
    hypothesis="H-084",
    owner="k0luchiy",
    seed=42,
    baseline="E-20261203-solo-ft-v3",
)

# H-084: PAL (position-aware learning). The only model change is the train-only additive
# `pos_tower(pos, feed_len)`: it absorbs the prod-ranker display bias of `train` and is
# never evaluated on val/test. `include_train_pos` is implied by `use_pos_tower`, so the
# `pos` column is read for train splits only.
nn = dict(
    use_pos_tower=True,
)
