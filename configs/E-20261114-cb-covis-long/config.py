_base_ = ["../E-20261114-cb-covis/config.py"]

experiment = dict(
    id="E-20261114-cb-covis-long",
    hypothesis="H-008",  # id from HYPOTHESES.md
    owner="MonoBear123",
    seed=42,
    baseline="E-20261114-cb-covis",    # experiment id to compare with (paired bootstrap on val)
)

# cb-covis peaked at 1400 of 1500 trees: same model, twice as many (the runner scores every 100).
model = dict(num_boost_round=3000)
