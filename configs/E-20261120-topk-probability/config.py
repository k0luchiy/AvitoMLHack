_base_ = ["../E-20261116-lgb-item-stats-40/config.py"]

experiment = dict(
    id="E-20261120-topk-probability",
    hypothesis="H-046",  # id from HYPOTHESES.md
    owner="k0luchiy",
    seed=42,
    baseline="",    # experiment id to compare with (paired bootstrap on val)
)

topk = dict(
    base_run="E-20261116-blend-40-2",
    folds=5,
    k=[10, 30],
    num_boost_round=200,
    bin_width=0.05,
    seed=0,
)
