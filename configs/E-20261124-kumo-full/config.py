_base_ = ["../E-20261119-kumo-icl/config.py"]

experiment = dict(
    id="E-20261124-kumo-full",
    hypothesis="H-039",  # Kumo Relational, in-context on val labels
    owner="k0luchiy",
    seed=42,
    baseline="E-20261124-blend-with-nn",
)

# No training; needs cf1 covis features and the `kumo` extra.
# Compliance: external pretrained model may only enter the final submission after human approval.
