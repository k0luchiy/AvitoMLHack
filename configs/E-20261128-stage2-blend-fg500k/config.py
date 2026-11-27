_base_ = ["../E-20261125-stage2-top3-400/config.py"]

experiment = dict(
    id="E-20261128-stage2-blend-fg500k",
    hypothesis="H-076",
    owner="k0luchiy",
    seed=42,
    baseline="E-20261128-blend-top3-feedgraph500k",
)

# Second stage (H-027 protocol) over the new best blend: 5-fold OOF on val labels,
# init_score from the blend, 400 rounds with early stopping.
cv = dict(folds=5, seed=0, with_train=False, init_from="E-20261128-blend-top3-feedgraph500k")
