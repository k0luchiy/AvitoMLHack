from avito_rank.features.context import DEFAULT_COLUMNS as _CONTEXT

_base_ = ["../E-20261124-lgb-covis-full/config.py"]

experiment = dict(
    id="E-20261125-lgb-gd1",
    hypothesis="H-063",
    owner="k0luchiy",
    seed=42,
    baseline="E-20261124-lgb-covis-full",
)

# H-063: add the diffusion feature version gd1 (E1 profiles from the cf1 pair table).
# Only after the full-val score-add gate (~15 min) passes: Delta >= +0.001, CI > 0,
# coverage >= 50% of val rows. Context ranks/deviations for the two main signals.
data = dict(
    extra_feature_versions=["cf1", "gd1"],
    context_columns=_CONTEXT + ["it_ctr", "it_ctr_debiased", "it_n", "it_pos_mean", "cf_sum", "cf_max",
                                "gd1_ch_max", "gd1_cc_max"],
)
