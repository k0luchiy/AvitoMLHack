_base_ = ["../E-20261126-nn-moddrop-p25/config.py"]

experiment = dict(
    id="E-20261126-nn-moddrop-decay",
    hypothesis="H-063",
    owner="antigravity",
    seed=42,
    baseline="E-20261126-next-item-gpu-control",
)

nn = dict(
    modality_dropout=0.50,
    modality_dropout_end=0.0,
    modality_dropout_decay_frac=0.5,
)
