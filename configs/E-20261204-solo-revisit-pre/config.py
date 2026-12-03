_base_ = ["../E-20261202-solo-pre-fast256/config.py"]

experiment = dict(
    id="E-20261204-solo-revisit-pre",
    hypothesis="H-088",
    owner="k0luchiy",
    seed=42,
    baseline="E-20261202-solo-pre-fast256",
)

# Short, matched updates on top of the same train-only Solo checkpoint.
nn = dict(
    init_weights="E-20261129-solo-pretrain",
    max_steps=2500,
    lr=1e-4,
)

auxiliary = dict(
    task="history_revisit",
    min_prefix_events=32,
    max_prefix_events=64,
    lookahead_events=16,
    require_distinct_intervening_item=True,
    deduplicate_overlapping_user_histories=True,
    label_shuffle=None,
    user_holdout_fraction=0.1,
    max_train_examples=120_000,
    max_holdout_examples=8192,
    batch_examples=128,
    user_embedding="zero",
    transfer_modules=["encoder", "item"],
)
