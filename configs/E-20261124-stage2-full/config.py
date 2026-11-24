_base_ = ["../E-20261116-cv-stage2-blend40/config.py"]

experiment = dict(
    id="E-20261124-stage2-full",
    hypothesis="H-027",  # second stage on val labels, cross-fitted
    owner="k0luchiy",
    seed=42,
    baseline="E-20261124-blend-with-nn",
)

cv = dict(folds=5, seed=0, with_train=False, init_from="E-20261124-blend-with-nn")
data = dict(train_files=0)
