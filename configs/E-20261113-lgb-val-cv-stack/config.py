from avito_rank.features.context import DEFAULT_COLUMNS as _CONTEXT

_base_ = ["../E-20261113-lgb-val-cv/config.py"]

experiment = dict(
    id="E-20261113-lgb-val-cv-stack",
    hypothesis="H-005",  # id from HYPOTHESES.md
    owner="MonoBear123",
    seed=42,
    baseline="E-20261113-lgb-hist-v1",    # experiment id to compare with (paired bootstrap on val)
)

# Same CV on val as the parent, plus the score of the train-only model E-20261113-lgb-hist-v1
# (val: its val_pred.parquet; test: test_pred.parquet from tools/predict.py) and its in-feed rank.
# The val model now only corrects that score, so it is smaller and slower: the parent peaked at
# 100 trees with lr 0.05 and 31 leaves.
data = dict(
    stack_from=["E-20261113-lgb-hist-v1"],
    context_columns=_CONTEXT + ["stack__E-20261113-lgb-hist-v1"],
)
model = dict(
    num_boost_round=1500,
    eval_every=25,
    params=dict(num_leaves=15, min_data_in_leaf=200, learning_rate=0.03),
)
