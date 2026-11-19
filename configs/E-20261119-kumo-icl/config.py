_base_ = ["../E-20261114-lgb-covis/config.py"]

experiment = dict(
    id="E-20261119-kumo-icl",
    hypothesis="H-039",  # id from HYPOTHESES.md
    owner="MonoBear123",
    seed=42,
    baseline="E-20261114-lgb-covis",    # experiment id to compare with (paired bootstrap on val)
)

# Features of lgb-covis (136 columns), no train rows: Kumo Relational reads labelled context rows from
# the other val folds (same user folds as H-027) and scores the held-out fold.
cv = dict(folds=5, seed=0, with_train=False)
model = dict(
    _delete_=True,
    type="kumo_icl",
    context_rows=10_000,
    neg_per_feed=20,
    draws=8,
    test_draws=2,
    seed=0,
    chunk=20_000,
    device="cuda",
    fp16=True,
)
hooks = [dict(type="logger"), dict(type="mlflow")]
