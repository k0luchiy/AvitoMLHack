_base_ = ["../E-20261124-nn-listwise-full/config.py"]

experiment = dict(
    id="E-20261125-nn-feed-graph",
    hypothesis="H-065",
    owner="k0luchiy",
    seed=42,
    baseline="E-20261124-lgb-covis-full",
)

# H-065: heterogeneous feed graph (U/H/C/Cat) with typed attention and cos/same-category
# edge biases; content + tabular branches, no IDs. Full feeds, GPU hiperf.
data = dict(
    train_files=0,
    train_from="2026-09-17",
    item_stats=True,
    item_stats_until="2026-09-15",
    extra_feature_versions=["cf1"],
)
nn = dict(
    arch="feed_graph", width=128, layers=3, heads=4, dropout=0.1, pointwise=False,
    candidate_attention=True, use_tabular=True, tabular_columns=None,
    attention_budget=1_000_000, lr=1e-3, weight_decay=1e-4, warmup=1000,
    max_steps=30000, eval_every=2000, batch_feeds=32, train_cap_t1=105,
    neg_per_feed=0, train_files=0, workers=4, device="cuda", amp=True,
)
