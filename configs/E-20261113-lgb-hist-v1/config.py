_base_ = ["../_base_/lgbm.py"]

experiment = dict(
    id="E-20261113-lgb-hist-v1",
    hypothesis="History-aware features (candidate vs history embeddings, categories, event types) "
               "+ in-feed context lift LightGBM lambdarank well above the 9-feature official baseline",
    owner="MonoBear123",
    seed=42,
    baseline="",
)
