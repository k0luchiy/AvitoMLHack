_base_ = ["../E-20261128-blend-top3-feedgraph500k/config.py"]

experiment = dict(
    id="E-20261129-blend-h074-fastple",
    hypothesis="H-076",
    owner="k0luchiy",
    seed=42,
    baseline="E-20261128-blend-top3-feedgraph500k",
)

# H-076 v2: three orthogonal families with weights fixed before looking at the result.
# GBDT keeps its 0.5 share from the accepted blend; the two saved graphs split the rest
# evenly, even though h074-fast-ft (0.38510) is slightly stronger than fast-ple (0.38424).
blend = dict(
    members=[
        "E-20261124-blend-top3",
        "E-20261128-nn-feed-graph-h074-fast-finetune",
        "E-20261128-nn-feed-graph-v2-fast-ple",
    ],
    weights=[0.5, 0.25, 0.25],
)
