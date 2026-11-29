_base_ = ["../E-20261128-stage2-blend-fg500k/config.py"]

experiment = dict(
    id="E-20261129-stage2-h074-fastple",
    hypothesis="H-076",
    owner="k0luchiy",
    seed=42,
    baseline="E-20261129-blend-h074-fastple",
)

# Same 5-fold OOF stage2 protocol as before, but on the stronger 3-family blend.
cv = dict(folds=5, seed=0, with_train=False, init_from="E-20261129-blend-h074-fastple")
