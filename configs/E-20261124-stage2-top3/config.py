_base_ = ["../E-20261116-cv-stage2-blend40/config.py"]

experiment = dict(
    id="E-20261124-stage2-top3",
    hypothesis="H-027",
    owner="k0luchiy",
    seed=42,
    baseline="E-20261124-blend-top3",
)

# Second stage (H-027) over the best full-data blend; trains on val folds only.
cv = dict(folds=5, seed=0, with_train=False, init_from="E-20261124-blend-top3")
data = dict(train_files=0)
