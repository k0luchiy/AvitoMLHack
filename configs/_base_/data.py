# Data and features shared by all experiments.
# feature_version names an immutable cache in $AVITO_WORK_DIR/features/<version>/.
data = dict(
    feature_version="v1",
    feature_blocks=["user_item", "candidate_set", "history_similarity", "history_category"],
    train_files=40,          # train shards used for fitting (each ~6.1k feeds, random in time)
    neg_per_feed=40,         # train only: keep all positives + up to N random negatives per feed
    context=True,            # in-feed rank / deviation features
    context_columns=None,    # None = avito_rank.features.context.DEFAULT_COLUMNS
    item_stats=False,        # join train-only item statistics
    item_stats_holdout_from=40,
    drop_features=[],
    pos_feature=False,       # train: shown position as a feature; val/test: constant below (never real pos)
    pos_inference_value=0,
)

evaluation = dict(monitor="ndcg")  # model selection on full val, official NDCG
