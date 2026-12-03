_base_ = ["../E-20261130-blend-all-diverse/config.py"]

experiment = dict(
    id="E-20261204-blend-h090",
    hypothesis="H-090",
    owner="k0luchiy",
    seed=42,
    baseline="E-20261130-blend-all-diverse",
)

blend = dict(
    members=[
        "E-20261204-solo-f123-ft",
        "E-20261129-solo-pretrain",
        "E-20261129-decoupled-lambda-ndcg",
        "E-20261128-nn-decoupled-v1",
        "E-20261128-nn-feed-graph-h074-fast-finetune",
        "E-20261124-blend-top3",
    ],
)
