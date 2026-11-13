_base_ = ["{{base_config}}"]

experiment = dict(
    id="{{id}}",
    hypothesis="{{hypothesis}}",  # id from HYPOTHESES.md
    owner="{{owner}}",
    seed=42,
    baseline="{{base}}",    # experiment id to compare with (paired bootstrap on val)
)

# Override only what this experiment changes, e.g.:
# data = dict(train_from="2026-09-17", item_stats=True)
# model = dict(params=dict(learning_rate=0.03))
