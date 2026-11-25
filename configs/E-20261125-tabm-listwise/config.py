_base_ = ["../E-20261124-lgb-covis-full/config.py"]

experiment = dict(
    id="E-20261125-tabm-listwise",
    hypothesis="H-064",
    owner="k0luchiy",
    seed=42,
    baseline="E-20261124-lgb-covis-full",
)

# H-064: TabM + PLE on the same candidate table as the GBDT (v1 + cf1 + item stats + context).
# `model` from the parent is ignored: training/tabm.py is selected by the `tabm` key.
tabm = dict(
    loss="listwise_softmax", k=8, hidden=(256, 128), dropout=0.1,
    lr=1e-3, weight_decay=1e-4, batch_feeds=64, epochs=3, eval_every=200,
    device="cuda", amp=True,
)
