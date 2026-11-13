_base_ = ["../E-20261113-lgb-item-stats/config.py"]

experiment = dict(
    id="E-20261113-lgb-category-numeric",
    hypothesis="H-004",  # id from HYPOTHESES.md
    owner="MonoBear123",
    seed=42,
    baseline="E-20261113-lgb-item-stats",    # experiment id to compare with (paired bootstrap on val)
)

# category_id stays a feature but as a plain number (codes 1..53, arbitrary order): no
# categorical splits, so the model cannot carve out per-category priors as freely.
model = dict(categorical=[])
