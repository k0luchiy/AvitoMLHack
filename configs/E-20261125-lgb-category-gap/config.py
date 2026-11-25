_base_ = ["../E-20261124-lgb-covis-full/config.py"]

experiment = dict(
    id="E-20261125-lgb-category-gap",
    hypothesis="H-059",
    owner="k0luchiy",
    seed=42,
    baseline="E-20261124-lgb-covis-full",
)

# H-059: x - max(x) within (feed_id, category_id) for f1, h_max and cf_sum.
# Computed at load time on the full feed, before negative sampling; v1/cf1 caches do not change.
data = dict(
    context_gap_columns=["f1", "h_max", "cf_sum"],
    context_gap_scope="category",
)
