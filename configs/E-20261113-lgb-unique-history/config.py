from avito_rank.features.context import DEFAULT_COLUMNS as _CONTEXT

_base_ = ["../E-20261113-lgb-item-stats/config.py"]

experiment = dict(
    id="E-20261113-lgb-unique-history",
    hypothesis="H-013",  # id from HYPOTHESES.md
    owner="MonoBear123",
    seed=42,
    baseline="E-20261113-lgb-item-stats",    # experiment id to compare with (paired bootstrap on val)
)

# H-013 block (src/avito_rank/features/blocks.py: history_unique) from its own cache version,
# joined to v1 by (feed_id, item_id); its two main candidate-level similarities also get in-feed
# ranks, like the other history similarities. Everything else is the parent's.
data = dict(
    extra_feature_versions=["v1-uniq"],
    context_columns=_CONTEXT + ["it_ctr", "it_ctr_debiased", "it_n", "it_pos_mean", "u_top5", "u_centroid"],
)
