from avito_rank.features.context import DEFAULT_COLUMNS as _CONTEXT

_base_ = ["../E-20261114-lgb-covis/config.py"]

experiment = dict(
    id="E-20261115-lgb-covis-user-cat",
    hypothesis="H-012",  # id from HYPOTHESES.md
    owner="MonoBear123",
    seed=42,
    baseline="E-20261114-lgb-covis",    # experiment id to compare with (paired bootstrap on val)
)

# User x category stats of the user's own train impressions (tools/build_user_cat_stats.py --until 2026-09-15):
# train rows 17-19.09 see impressions before 15.09, val/test of all train. CTR and lift are ranked inside the feed.
data = dict(
    user_cat_stats=True,
    context_columns=_CONTEXT + ["it_ctr", "it_ctr_debiased", "it_n", "it_pos_mean", "cf_sum", "cf_max", "uc_ctr", "uc_lift"],
)
