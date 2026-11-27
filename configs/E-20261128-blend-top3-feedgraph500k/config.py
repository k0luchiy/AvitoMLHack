_base_ = ["../E-20261124-blend-top3/config.py"]

experiment = dict(
    id="E-20261128-blend-top3-feedgraph500k",
    hypothesis="H-076",
    owner="k0luchiy",
    seed=42,
    baseline="E-20261127-blend-top3-feedgraph100k",
)

# Equal trust: the 500k graph is stronger solo (0.38368 vs 0.37954), but GBDT is a
# different error family; 0.5/0.5 was fixed before seeing the weight grid.
blend = dict(
    members=["E-20261124-blend-top3", "E-20261127-nn-feed-graph-500k"],
    weights=[0.5, 0.5],
)
