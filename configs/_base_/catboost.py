# CatBoost YetiRank (H-008), model and hooks only. Needs `uv sync --extra catboost`.
# Put it after a data/lgbm parent: _base_ = ["../E-.../config.py", "../_base_/catboost.py"];
# `_delete_` replaces the parent's LightGBM model dict instead of merging params into it.

model = dict(
    _delete_=True,
    type="catboost_ranker",
    num_boost_round=1500,
    eval_every=100,
    params=dict(
        loss_function="YetiRank",
        learning_rate=0.1,
        depth=8,
        l2_leaf_reg=10.0,
        border_count=254,
        random_strength=1.0,
        thread_count=14,
        random_seed=1,
    ),
)

hooks = [
    dict(type="logger"),
    dict(type="early_stopping", patience=4),
    dict(type="mlflow"),
]
