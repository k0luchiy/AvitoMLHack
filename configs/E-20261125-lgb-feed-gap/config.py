_base_ = ["../E-20261124-lgb-covis-full/config.py"]

experiment = dict(
    id="E-20261125-lgb-feed-gap",
    hypothesis="H-059",
    owner="k0luchiy",
    seed=42,
    baseline="E-20261124-lgb-covis-full",
)

# H-059 control: the same x - max(x), but over the whole feed. Separates the category
# grouping from simply replacing the feed mean with the feed maximum.
data = dict(
    context_gap_columns=["f1", "h_max", "cf_sum"],
    context_gap_scope="feed",
)
