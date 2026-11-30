_base_ = ["../E-20261130-solo-finetune-v2/config.py"]

experiment = dict(
    id="E-20261201-solo-ft-softmax",
    hypothesis="H-078",
    owner="k0luchiy",
    seed=42,
    baseline="E-20261130-solo-finetune-v2",
)

# Loss diversity inside Solo: the only change is listwise_lambda_ndcg -> listwise_softmax
# at the same 60k budget. An orthogonal loss usually adds to the final blend.
checkpoint = dict(save_every=5000, keep_last=2, save_best=True)

nn = dict(
    loss="listwise_softmax",
    max_steps=60000,
    eval_every=10000,
)
