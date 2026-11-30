_base_ = ["../E-20261129-decoupled-lambda-ndcg/config.py"]

experiment = dict(
    id="E-20261201-dec-w256-lambda",
    hypothesis="H-077",
    owner="k0luchiy",
    seed=42,
    baseline="E-20261129-decoupled-lambda-ndcg",
)

# Width ablation for Decoupled: 192x6 -> 256x8 at the same loss, window, seed and budget.
checkpoint = dict(save_every=10000, keep_last=2, save_best=True)

nn = dict(
    width=256,
    heads=8,
    max_steps=200000,
    eval_every=10000,
)
