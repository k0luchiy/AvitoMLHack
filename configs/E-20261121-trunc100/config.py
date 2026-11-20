_base_ = ["../E-20261116-lgb-item-stats-40/config.py"]

experiment = dict(
    id="E-20261121-trunc100",
    hypothesis="H-052",
    owner="k0luchiy",
    seed=42,
    baseline="E-20261116-lgb-item-stats-40",  # baseline uses truncation 30
)

# H-052: let lambdarank consider a deeper prefix (100) of each feed.
model = dict(params=dict(lambdarank_truncation_level=100))
