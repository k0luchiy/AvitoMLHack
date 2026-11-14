from avito_rank.features.context import DEFAULT_COLUMNS as _CONTEXT

_base_ = ["../E-20261113-lgb-item-stats/config.py"]

experiment = dict(
    id="E-20261114-lgb-covis",
    hypothesis="H-023",  # id from HYPOTHESES.md
    owner="MonoBear123",
    seed=42,
    baseline="E-20261113-lgb-item-stats",    # experiment id to compare with (paired bootstrap on val)
)

# Co-visitation from train histories (tools/build_covis.py --version cf1 --until 2026-09-15
# --train-from 2026-09-17 --train-files 170): train rows 17-19.09 (as in the parent) see pairs of feeds
# before 15.09, val/test of all train. Sum and max are also ranked inside the feed.
data = dict(
    extra_feature_versions=["cf1"],
    load_threads=3,  # +9 columns: 6 parallel shard loads exceed 15 GB RAM (same rows)
    context_columns=_CONTEXT + ["it_ctr", "it_ctr_debiased", "it_n", "it_pos_mean", "cf_sum", "cf_max"],
)
