_base_ = ["../E-20261130-blend-all-diverse/config.py"]

experiment = dict(
    id="E-20261203-blend-all-diverse-cv",
    hypothesis="H-086",
    owner="k0luchiy",
    seed=42,
    baseline="E-20261130-blend-all-diverse",
)

# H-086: one same-family slot swap, all weights fixed before evaluation.
# `solo-val-cv` (0.39132 val, +0.00034 aged over fast256) replaces `solo-finetune-v2`
# (0.39096) at the same 0.45 weight; the other five members are untouched.
blend = dict(
    members=[
        "E-20261203-solo-val-cv",
        "E-20261129-solo-pretrain",
        "E-20261129-decoupled-lambda-ndcg",
        "E-20261128-nn-decoupled-v1",
        "E-20261128-nn-feed-graph-h074-fast-finetune",
        "E-20261124-blend-top3",
    ],
    weights=[0.45, 0.1, 0.18, 0.07, 0.1, 0.1],
)
