_base_ = ["../E-20261114-nn-history/config.py"]

experiment = dict(
    id="E-20261126-nn-history-moddrop",
    hypothesis="H-071",
    owner="antigravity",
    seed=42,
    baseline="E-20261114-nn-history",
)

# Step 1B: full NNRanker (width=128, batch=64, AMP, workers=4, all 512 shards) with modality dropout.
nn = dict(modality_dropout=0.25)
