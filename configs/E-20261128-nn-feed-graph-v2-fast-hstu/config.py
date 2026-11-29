_base_ = ["../E-20261128-nn-feed-graph-v2-fast-ple/config.py"]

experiment = dict(
    id="E-20261128-nn-feed-graph-v2-fast-hstu",
    hypothesis="H-073",
    owner="k0luchiy",
    seed=42,
    baseline="E-20261128-nn-feed-graph-v2-fast-ple",
)

# HSTU pointwise attention on the fast PLE graph (typed edge bias disabled).
# Low-memory launch: the A100 node is Slurm-memory-bound, so use fewer data-loader workers
# to fit the free ~16 GB without waiting for a 80 GB solo/decoupled job to finish.
nn = dict(
    pointwise="hstu",
    workers=3,
    prefetch_factor=1,
)
