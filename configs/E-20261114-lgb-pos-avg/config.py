_base_ = ["../E-20261113-lgb-item-stats/config.py"]

experiment = dict(
    id="E-20261114-lgb-pos-avg",
    hypothesis="H-007",  # id from HYPOTHESES.md
    owner="MonoBear123",
    seed=42,
    baseline="E-20261113-lgb-item-stats",    # experiment id to compare with (paired bootstrap on val)
)

# H-007: shown position as a train feature (real `pos`); val/test never read `pos` — the model is scored
# with each constant below and the scores are averaged (marginalising the position, random in val/test).
# The set is the one from the H-002 analysis, fixed before this run.
data = dict(pos_feature=True, pos_inference_value=[0, 10, 20, 40, 63, 100])
