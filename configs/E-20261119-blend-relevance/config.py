_base_ = ["../E-20261119-lgb-relevance/config.py"]

experiment = dict(
    id="E-20261119-blend-relevance",
    hypothesis="H-041",  # id from HYPOTHESES.md
    owner="k0luchiy",
    seed=42,
    baseline="E-20261116-blend-40-2",    # experiment id to compare with (paired bootstrap on val)
)

blend = dict(
    members=["E-20261119-lgb-relevance", "E-20261116-blend-40-2"],
    weights=None,
)
