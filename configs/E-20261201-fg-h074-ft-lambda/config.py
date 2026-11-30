_base_ = ["../E-20261128-nn-feed-graph-h074-fast-finetune/config.py"]

experiment = dict(
    id="E-20261201-fg-h074-ft-lambda",
    hypothesis="H-074",
    owner="k0luchiy",
    seed=42,
    baseline="E-20261128-nn-feed-graph-h074-fast-finetune",
)

# Targeted FeedGraph test: the same H-074 finetune (same pretrain, window, seed) with the
# only change loss=listwise_lambda_ndcg, which gave +0.00163 on Decoupled and lifted 101-300.
checkpoint = dict(save_every=10000, keep_last=2, save_best=True)

nn = dict(
    loss="listwise_lambda_ndcg",
    max_steps=80000,
    eval_every=10000,
)
