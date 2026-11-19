_base_ = ["../E-20261116-cv-stage2-blend40/config.py"]

experiment = dict(
    id="E-20261119-cv-stage2-risk",
    hypothesis="H-027",  # id from HYPOTHESES.md
    owner="k0luchiy",
    seed=42,
    baseline="E-20261116-cv-stage2-blend40",    # experiment id to compare with (paired bootstrap on val)
)

data = dict(stack_from=["E-20261119-expected-loss-risk"])
