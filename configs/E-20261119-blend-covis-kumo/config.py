_base_ = ["../E-20261114-blend-covis/config.py"]

experiment = dict(
    id="E-20261119-blend-covis-kumo",
    hypothesis="H-039",  # id from HYPOTHESES.md
    owner="MonoBear123",
    seed=42,
    baseline="E-20261114-blend-covis",    # experiment id to compare with (paired bootstrap on val)
)

# The four blend-covis members + the Kumo Relational score, equal weights (z-scores inside the feed).
blend = dict(
    members=["E-20261114-lgb-covis", "E-20261114-lgb-covis-s2", "E-20261114-lgb-covis-unbiased",
             "E-20261114-cb-covis", "E-20261119-kumo-icl"],
    weights=None,
)
