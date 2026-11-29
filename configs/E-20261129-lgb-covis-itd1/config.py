_base_ = ["../E-20261124-lgb-covis-full/config.py"]

experiment = dict(
    id="E-20261129-lgb-covis-itd1",
    hypothesis="H-067",
    owner="k0luchiy",
    seed=42,
    baseline="E-20261124-lgb-covis-full",
)

# H-067: itd1 adds per-item daily activity dynamics (last active day, 2-day counts,
# slope, ctr of the last 2 days, peak day). Train rows see only feeds before 15.09;
# val/test see all train. Time holdout mirrors item_stats/cf1.
data = dict(
    extra_feature_versions=["cf1", "itd1"],
    train_files=0,
)

checkpoint = dict(save_every=100, keep_last=2, save_best=True)
