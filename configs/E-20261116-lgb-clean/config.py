_base_ = ["../E-20261116-lgb-item-stats-40/config.py"]

experiment = dict(
    id="E-20261116-lgb-clean",
    hypothesis="H-032",  # id from HYPOTHESES.md
    owner="k0luchiy",
    seed=42,
    baseline="E-20261116-lgb-item-stats-40",    # experiment id to compare with (paired bootstrap on val)
)

data = dict(drop_features=['item_norm', 'user_norm', 'emb_missing', 'h_max_t5', 'h_max_t6', 'h_max_t7', 'h_max_t8', 'h_max_t9', 'h_max_t10', 'h_max_s3', 'h_max_s4', 'h_max_s5', 'h_cnt_t1', 'f2', 'f4', 'cos', 'f2_rk', 'f2_dm', 'f4_rk', 'f4_dm', 'cos_rk', 'cos_dm'])
