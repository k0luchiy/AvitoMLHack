_base_ = ["../E-20261114-lgb-covis/config.py"]

experiment = dict(
    id="E-20261126-lgb-covis-sasrec",
    hypothesis="H-072",
    owner="antigravity",
    seed=42,
    baseline="E-20261114-lgb-covis",
)

# Step 2.4: attach seq_sasrec_v1 (exported from HistorySASRec trained strictly on < 2026-09-17).
data = dict(
    extra_feature_versions=["cf1", "seq_sasrec_v1"],
)
