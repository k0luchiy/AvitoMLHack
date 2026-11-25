# Data and features shared by all experiments.
# feature_version names an immutable cache in $AVITO_WORK_DIR/features/<version>/.
data = dict(
    feature_version="v1",
    feature_blocks=["user_item", "candidate_set", "history_similarity", "history_category"],
    extra_feature_versions=[],  # caches built with only new blocks, joined by (feed_id, item_id); v1 stays as is
    train_files=40,          # train shards used for fitting (each ~6.1k feeds, random in time)
    neg_per_feed=40,         # train only: keep all positives + up to N random negatives per feed
    neg_per_feed_large=0,    # H-050: neg budget for feeds with len > large_feed_threshold (0 = disabled)
    large_feed_threshold=0,  # H-050: feed size above which neg_per_feed_large applies
    neg_hard_per_feed=0,     # train only: of neg_per_feed, up to N hardest by mean in-feed rank of neg_hard_columns (H-016)
    neg_hard_columns=["h_max", "cos"],  # need context features (<col>_rk) for these columns
    neg_viewed_margin=None,  # train only: negatives only with pos <= last click pos + margin (None = whole feed)
    feed_weight=None,        # None | "balanced" | "sqrt" | "size_power": sample weight (LGBM regular runs)
    feed_weight_alpha=0.5,   # size_power exponent
    pos_weight_alpha=1.0,    # H-051: additional weight for feeds with exactly one positive
    oof_folds=5,             # H-056: folds for OOF base scores on train
    oof_rounds=100,          # H-056: boosting rounds for OOF models
    error_weight_alpha=1.0,  # H-056: extra weight for high-loss feeds
    error_weight_top_q=0.2,  # H-056: top share of high-loss feeds
    inversion_alpha=1.0,     # H-057: strength of position-weighted negatives
    count_ratios=False,      # add h_cnt_*/h_n*/u_n normalized by hist_len
    context=True,            # in-feed rank / deviation features
    context_columns=None,    # None = avito_rank.features.context.DEFAULT_COLUMNS
    context_gap_columns=[],  # H-059: x - max(x) within feed or (feed, category)
    context_gap_scope="category",  # category | feed | both
    train_from=None,         # train only: keep feeds from this MSK date ("2026-09-17"), whole feeds
    train_until=None,        # train only: keep feeds before this MSK date
    item_stats=False,        # join train-only item statistics (tools/build_item_stats.py)
    item_stats_until="2026-09-15",  # train rows see stats of feeds before it; needs train_from >= it
    user_cat_stats=False,    # join user x category stats of train impressions (H-012, tools/build_user_cat_stats.py)
    user_cat_stats_until=None,  # None = item_stats_until; train rows must start at or after it
    eval_item_stats_until=None,  # val/test only: stats of feeds before this date instead of all train (H-025)
    load_threads=None,       # shards loaded in parallel (None = 6); fewer lowers the peak memory, rows are the same
    stack_from=[],           # val/test only (cv runs): scores of earlier experiments as features stack__<id>
    drop_features=[],
    pos_feature=False,       # train: shown position as a feature; val/test: constant below (never real pos)
    pos_inference_value=0,   # one constant, or a list: val/test scores averaged over these positions (H-007)
)

evaluation = dict(monitor="ndcg")  # model selection on full val, official NDCG
