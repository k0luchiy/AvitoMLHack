_base_ = ["data.py"]

model = dict(
    type="lgbm_ranker",
    num_boost_round=3000,
    eval_every=100,
    params=dict(
        objective="lambdarank",
        lambdarank_truncation_level=30,
        learning_rate=0.05,
        num_leaves=63,
        min_data_in_leaf=200,
        feature_fraction=0.7,
        bagging_fraction=0.8,
        bagging_freq=1,
        lambda_l2=10.0,
        max_bin=255,
        num_threads=14,
        seed=1,
    ),
)

hooks = [
    dict(type="logger"),
    dict(type="early_stopping", patience=6),
    dict(type="mlflow"),
]
