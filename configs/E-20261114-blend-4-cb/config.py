_base_ = ["../E-20261113-blend-stats-feeds-posbias/config.py"]

experiment = dict(
    id="E-20261114-blend-4-cb",
    hypothesis="H-008",  # id from HYPOTHESES.md
    owner="MonoBear123",
    seed=42,
    baseline="E-20261113-blend-stats-feeds-posbias",    # experiment id to compare with (paired bootstrap on val)
)

# H-008, main effect: CatBoost YetiRank (E-20261114-cb-yetirank) added to the accepted three-LightGBM blend.
# Equal weights over the four runs (mean of in-feed z-scores); composition fixed before the CatBoost run finished.
blend = dict(
    members=["E-20261113-lgb-item-stats", "E-20261113-lgb-more-feeds", "E-20261113-lgb-position-unbiased",
             "E-20261114-cb-yetirank"],
    weights=None,
)
