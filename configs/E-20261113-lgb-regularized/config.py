_base_ = ["../E-20261113-lgb-item-stats/config.py"]

experiment = dict(
    id="E-20261113-lgb-regularized",
    hypothesis="H-010",  # id from HYPOTHESES.md
    owner="MonoBear123",
    seed=42,
    baseline="E-20261113-lgb-item-stats",    # experiment id to compare with (paired bootstrap on val)
)

# The parent peaks at 300 trees (lr 0.05) and then degrades on val: it fits train-specific
# structure. Smaller steps, smaller and better-populated leaves, fewer features per tree.
model = dict(params=dict(learning_rate=0.03, num_leaves=31, min_data_in_leaf=1000, feature_fraction=0.5))
