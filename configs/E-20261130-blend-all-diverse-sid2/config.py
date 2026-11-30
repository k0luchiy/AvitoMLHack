_base_ = ["../E-20261130-blend-all-diverse/config.py"]

experiment = dict(
    id="E-20261130-blend-all-diverse-sid2",
    hypothesis="H-076",
    owner="k0luchiy",
    seed=42,
    baseline="E-20261130-blend-all-diverse",
)

# Split the 10% GBDT anchor into 5% blend-top3 + 5% lgb-covis-sid2 (which gained +0.0041 on cold_frac>=0.5).
blend = dict(
    members=[
        "E-20261130-solo-finetune-v2",
        "E-20261129-solo-pretrain",
        "E-20261129-decoupled-lambda-ndcg",
        "E-20261128-nn-decoupled-v1",
        "E-20261128-nn-feed-graph-h074-fast-finetune",
        "E-20261124-blend-top3",
        "E-20261130-lgb-covis-sid2",
    ],
    weights=[0.45, 0.10, 0.18, 0.07, 0.10, 0.05, 0.05],
)
