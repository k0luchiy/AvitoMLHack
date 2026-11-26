_base_ = ["../E-20261126-nn-moddrop-p25/config.py"]

experiment = dict(
    id="E-20261126-nn-moddrop-p40",
    hypothesis="H-071",
    owner="antigravity",
    seed=42,
    baseline="E-20261126-next-item-gpu-control",
)

nn = dict(modality_dropout=0.40)
