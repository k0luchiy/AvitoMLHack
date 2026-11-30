_base_ = ["../E-20261130-blend-decoupled-lambda/config.py"]

experiment = dict(
    id="E-20261130-blend-all-diverse",
    hypothesis="H-076",
    owner="k0luchiy",
    seed=42,
    baseline="E-20261130-solo-finetune-v2",
)

# Weights fixed a priori before evaluation; no val tuning.
blend = dict(
    members=[
        "E-20261130-solo-finetune-v2",
        "E-20261129-solo-pretrain",
        "E-20261129-decoupled-lambda-ndcg",
        "E-20261128-nn-decoupled-v1",
        "E-20261128-nn-feed-graph-h074-fast-finetune",
        "E-20261124-blend-top3",
    ],
    weights=[0.45, 0.1, 0.18, 0.07, 0.1, 0.1],
)
