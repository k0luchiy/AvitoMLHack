_base_ = ["../E-20261130-lgb-covis-sid1/config.py"]

experiment = dict(
    id="E-20261130-lgb-covis-sid2",
    hypothesis="H-079",
    owner="k0luchiy",
    seed=42,
    baseline="E-20261124-lgb-covis-full",
)

# sid2: same RQ-KMeans/SID features as sid1, but counts and log-counts are normalised
# per million feeds (train `until` vs full are comparable), plus history-normalised
# sid_cf_mean / sid_cf_rec_mean. Everything else is identical to the sid1 gate.
data = dict(
    extra_feature_versions=["cf1", "sid2"],
    train_files=0,
)

checkpoint = dict(save_every=100, keep_last=2, save_best=True)
