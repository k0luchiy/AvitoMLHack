_base_ = ["../E-20261130-solo-finetune-v2/config.py"]

experiment = dict(
    id="E-20261201-solo-ft-2win",
    hypothesis="H-080",
    owner="k0luchiy",
    seed=42,
    baseline="E-20261130-solo-finetune-v2",
)

# H-080: the same pretrain, LR, seed and 200k budget as solo-finetune-v2; the only change is
# that the collab branch also sees 13-16.09 (item_stats until 09-11, cf1_w1 with a 2-day gap).
data = dict(
    train_from=None,
    train_until=None,
    item_stats=True,
    item_stats_until="2026-09-15",
    extra_feature_versions=["cf1"],
    train_windows=[
        dict(train_from="2026-09-13", train_until="2026-09-17",
             item_stats_until="2026-09-11", extra_feature_versions=["cf1_w1"]),
        dict(train_from="2026-09-17", train_until=None,
             item_stats_until="2026-09-15", extra_feature_versions=["cf1"]),
    ],
)

checkpoint = dict(save_every=10000, keep_last=2, save_best=True)

nn = dict(
    max_steps=200000,
    eval_every=10000,
)
