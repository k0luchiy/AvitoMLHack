_base_ = ["../E-20261113-blend-stats-feeds-posbias/config.py"]

experiment = dict(
    id="E-20261114-blend-3-nn",
    hypothesis="H-006",  # id from HYPOTHESES.md
    owner="MonoBear123",
    seed=42,
    baseline="E-20261113-blend-stats-feeds-posbias",    # experiment id to compare with (paired bootstrap on val)
)

# H-006, main effect: the neural ranker (E-20261114-nn-history) added to the accepted three-model blend.
# Equal weights over the four runs; composition fixed before the neural run finished.
blend = dict(
    members=["E-20261113-lgb-item-stats", "E-20261113-lgb-more-feeds", "E-20261113-lgb-position-unbiased",
             "E-20261114-nn-history"],
    weights=None,
)
