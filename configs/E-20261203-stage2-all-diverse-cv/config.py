_base_ = ["../E-20261130-stage2-all-diverse/config.py"]

experiment = dict(
    id="E-20261203-stage2-all-diverse-cv",
    hypothesis="H-076",
    owner="k0luchiy",
    seed=42,
    baseline="E-20261130-stage2-all-diverse",
)

# H-076 continuation: same 5-fold OOF Stage2 (seed 0, no train rows), but on top of the
# val-best `blend-all-diverse-cv` (0.39251) instead of `blend-all-diverse` (0.39199).
cv = dict(folds=5, seed=0, with_train=False, init_from="E-20261203-blend-all-diverse-cv")
