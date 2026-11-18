_base_ = ["../E-20261116-lgb-item-stats-40/config.py"]

experiment = dict(
    id="E-20261116-cv-stage2-blend40",
    hypothesis="H-027",  # id from HYPOTHESES.md
    owner="k0luchiy",
    seed=42,
    baseline="E-20261116-blend-40-2",    # experiment id to compare with (paired bootstrap on val)
)

cv = dict(folds=5, seed=0, with_train=False, init_from="E-20261116-blend-40-2")
model = dict(
    num_boost_round=100,
    eval_every=10,
    params=dict(
        learning_rate=0.02,
        num_leaves=7,
        min_data_in_leaf=400,
        lambda_l2=50.0,
        feature_fraction=0.5,
        lambdarank_truncation_level=300,
    ),
)
