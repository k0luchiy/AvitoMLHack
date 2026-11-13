from avito_rank.features.context import DEFAULT_COLUMNS as _CONTEXT

_base_ = ["../E-20261113-lgb-recent-days/config.py"]

experiment = dict(
    id="E-20261113-lgb-item-stats",
    hypothesis="H-003",  # id from HYPOTHESES.md
    owner="MonoBear123",
    seed=42,
    baseline="E-20261113-lgb-recent-days",    # experiment id to compare with (paired bootstrap on val)
)

# Train rows are 17-19.09 (from the parent); they see stats of feeds before 15.09, val/test of all
# train (tools/build_item_stats.py --until 2026-09-15). Stats are also ranked inside the feed.
data = dict(
    item_stats=True,
    item_stats_until="2026-09-15",
    context_columns=_CONTEXT + ["it_ctr", "it_ctr_debiased", "it_n", "it_pos_mean"],
)
