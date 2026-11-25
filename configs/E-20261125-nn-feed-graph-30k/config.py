_base_ = ["../E-20261125-nn-feed-graph/config.py"]

experiment = dict(
    id="E-20261125-nn-feed-graph-30k",
    hypothesis="H-065",
    owner="k0luchiy",
    seed=42,
    baseline="E-20261125-nn-feed-graph",
)

# Full budget after the 6k screen (0.34916, best step 5000, curve still rising).
# At the measured ~7.5 steps/s this is about an hour; the hiperf limit is 20 h.
nn = dict(max_steps=30000, eval_every=2000)
