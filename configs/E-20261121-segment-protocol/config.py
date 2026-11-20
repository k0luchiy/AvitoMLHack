# H-055 — protocol-only experiment: NO MODEL IS TRAINED here.
#
# The segment metrics (feed_size / n_pos / history / recall@30 / miss@30) are
# produced for every experiment in this series by runner._slices (PR #110).
# This config exists only to register the protocol change in HYPOTHESES.md.
experiment = dict(
    id="E-20261121-segment-protocol",
    hypothesis="H-055",
    owner="k0luchiy",
    seed=42,
    baseline="",
)
