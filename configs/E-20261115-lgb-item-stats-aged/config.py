_base_ = ["../E-20261115-lgb-item-stats-repro/config.py"]

experiment = dict(
    id="E-20261115-lgb-item-stats-aged",
    hypothesis="H-025",  # id from HYPOTHESES.md
    owner="k0luchiy",
    seed=42,
    baseline="E-20261115-lgb-item-stats-repro",    # experiment id to compare with (paired bootstrap on val)
)

data = dict(item_stats_until="2026-09-11", load_threads=2)
