_base_ = ["../E-20261124-blend-top3/config.py"]

experiment = dict(
    id="E-20261130-blend-decoupled-lambda",
    hypothesis="H-076",
    owner="k0luchiy",
    seed=42,
    baseline="E-20261128-blend-top3-feedgraph500k",
)

# Weights fixed before looking at the result: the two strongest single models get
# 0.4 each, the older one-phase Decoupled gets 0.2 for diversity. No val tuning.
blend = dict(
    members=[
        "E-20261124-blend-top3",
        "E-20261129-decoupled-lambda-ndcg",
        "E-20261128-nn-decoupled-v1",
    ],
    weights=[0.4, 0.4, 0.2],
)
