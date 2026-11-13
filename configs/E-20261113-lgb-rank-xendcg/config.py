_base_ = ["../E-20261113-lgb-item-stats/config.py"]

experiment = dict(
    id="E-20261113-lgb-rank-xendcg",
    hypothesis="H-017",  # id from HYPOTHESES.md
    owner="MonoBear123",
    seed=42,
    baseline="E-20261113-lgb-item-stats",    # experiment id to compare with (paired bootstrap on val)
)

# Only the ranking loss changes; data, features, other parameters and seed are the parent's.
# lambdarank_truncation_level stays in params but does not apply to rank_xendcg.
model = dict(params=dict(objective="rank_xendcg"))
