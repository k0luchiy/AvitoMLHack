_base_ = ["../E-20261124-stage2-top3/config.py"]

experiment = dict(
    id="E-20261125-stage2-top3-400",
    hypothesis="H-027",
    owner="k0luchiy",
    seed=42,
    baseline="E-20261124-stage2-top3",
)

# The 100-round run stopped at its last evaluated step (best_step=100), so it was truncated.
# Give the same second stage more rounds with early stopping; nothing else changes.
model = dict(num_boost_round=400, eval_every=20)
