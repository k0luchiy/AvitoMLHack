_base_ = ["../E-20261128-nn-feed-graph-v2-tabnorm/config.py"]

experiment = dict(
    id="E-20261128-nn-feed-graph-v2-fixes",
    hypothesis="H-073",
    owner="k0luchiy",
    seed=42,
    baseline="E-20261127-nn-feed-graph-500k",
)

# Step A: tabular_norm="log1p" + _one_hot fix + init scale fix (item/user 0.25, emb 0.05)
# + EMA 0.9995 (best val checkpoint) + no_decay + betas=(0.9, 0.98) + attention_budget=1.8M.
nn = dict(
    fix_init=True,
    train_files=0,
    workers=6,
    attention_budget=1_800_000,
    max_steps=300000,
    eval_every=10000,
)
