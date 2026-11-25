_base_ = ["../E-20261125-mono-raw/config.py"]

experiment = dict(
    id="E-20261125-mono-stm",
    hypothesis="H-058",  # id from HYPOTHESES.md
    owner="MonoBear123",
    seed=42,
    baseline="E-20261125-mono-raw",    # experiment id to compare with (paired bootstrap on val)
)

nn = dict(use_neuromorphic=True)
