_base_ = ["../E-20261124-blend-top3/config.py"]

experiment = dict(
    id="E-20261127-blend-top3-feedgraph100k",
    hypothesis="H-065",
    owner="k0luchiy",
    seed=42,
    baseline="E-20261124-blend-top3",
)

# Fixed 4:1 blend: the 100k feedgraph scored 0.37867 solo and +0.00222 in this mix.
blend = dict(
    members=["E-20261124-blend-top3", "E-20261127-nn-feed-graph-100k"],
    weights=[0.8, 0.2],
)
