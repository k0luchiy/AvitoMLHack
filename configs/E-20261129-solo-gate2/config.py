_base_ = ["../E-20261129-solo-gate1/config.py"]

experiment = dict(
    id="E-20261129-solo-gate2",
    hypothesis="H-078",
    owner="k0luchiy",
    seed=42,
    baseline="E-20261129-solo-gate1",
)

# Gate 2 (100k ablation): add HybridListwiseLambdaNDCG loss + hybrid Softmax/HSTU heads.
nn = dict(
    loss="listwise_lambda_ndcg",
    hybrid_hstu=True,
)
