_base_ = ["../E-20261113-lgb-hist-v1/config.py"]

experiment = dict(
    id="E-20261113-lgb-val-cv",
    hypothesis="H-005",  # id from HYPOTHESES.md
    owner="MonoBear123",
    seed=42,
    baseline="E-20261113-lgb-hist-v1",    # experiment id to compare with (paired bootstrap on val)
)

# Learn from val labels (shuffled like test) with 5-fold CV by user; train is not used.
# Same features as the baseline (v1 + context); a smaller model for ~1.1M rows per fold.
cv = dict(folds=5, seed=0, with_train=False)
model = dict(
    num_boost_round=3000,
    eval_every=50,
    params=dict(num_leaves=31, min_data_in_leaf=100, learning_rate=0.05),
)
