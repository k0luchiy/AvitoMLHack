_base_ = ["../E-20261113-lgb-hist-v1/config.py"]

experiment = dict(
    id="E-20261113-lgb-pos-debias",
    hypothesis="Shown position as a train-only feature (constant at inference) separates position bias "
               "from relevance and improves val NDCG",
    owner="MonoBear123",
    seed=42,
    baseline="E-20261113-lgb-hist-v1",
)

data = dict(pos_feature=True, pos_inference_value=0)
