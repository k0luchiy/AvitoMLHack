_base_ = ["../E-20261129-decoupled-lambda-ndcg/config.py"]

experiment = dict(
    id="E-20261201-dec-lam-2win",
    hypothesis="H-077",
    owner="k0luchiy",
    seed=42,
    baseline="E-20261129-decoupled-lambda-ndcg",
)

# Decoupled already gives the second-largest proven ensemble gain (+0.00108 inside
# all-diverse). Same architecture and loss, only the two honest train windows (H-080 loader).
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
