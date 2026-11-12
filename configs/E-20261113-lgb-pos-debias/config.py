_base_ = ["../E-20261113-lgb-hist-v1/config.py"]

experiment = dict(
    id="E-20261113-lgb-pos-debias",
    hypothesis="H-002",  # id from HYPOTHESES.md
    owner="MonoBear123",
    seed=42,
    baseline="E-20261113-lgb-hist-v1",
)

data = dict(pos_feature=True, pos_inference_value=0)
