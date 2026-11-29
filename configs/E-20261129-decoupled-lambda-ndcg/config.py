_base_ = ["../E-20261128-nn-decoupled-v1/config.py"]

experiment = dict(
    id="E-20261129-decoupled-lambda-ndcg",
    hypothesis="H-077",
    owner="k0luchiy",
    seed=42,
    baseline="E-20261128-nn-decoupled-v1",
)

# Loss diversity: replace listwise_softmax with the hybrid LambdaNDCG loss that is
# currently winning on Solo gate2. Same architecture/budget as decoupled-v1 so the
# comparison is clean; PLE + tabular already in the base config.
checkpoint = dict(save_every=10000, keep_last=2, save_best=True)

nn = dict(
    loss="listwise_lambda_ndcg",
    max_steps=300000,
    eval_every=10000,
)

hooks = [
    dict(type="logger"),
    dict(type="early_stopping", patience=8),
    dict(type="mlflow"),
]
