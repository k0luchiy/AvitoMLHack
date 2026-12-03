_base_ = ["../E-20261113-lgb-hist-v1/config.py"]

experiment = dict(
    id="E-20261203-lgb-error-teacher",
    hypothesis="H-087",
    owner="MonoBear123",
    seed=42,
    baseline="E-20261113-lgb-hist-v1",
)

data = dict(
    train_until="2026-09-17",
    drop_features=["h_argmax_src", "h_max_s0", "h_max_s1", "h_max_s2", "h_max_s3", "h_max_s4", "h_max_s5"],
)
model = dict(num_boost_round=800, eval_every=800)
hooks = [dict(type="logger"), dict(type="mlflow")]
