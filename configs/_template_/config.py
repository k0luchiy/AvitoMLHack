_base_ = ["{{base_config}}"]

experiment = dict(
    id="{{id}}",
    hypothesis="",          # one line: what we expect and why
    owner="{{owner}}",
    seed=42,
    baseline="{{base}}",    # experiment id to compare with (paired bootstrap on val)
)

# Override only what this experiment changes, e.g.:
# data = dict(item_stats=True)
# model = dict(params=dict(learning_rate=0.03))
