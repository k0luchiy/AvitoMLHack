_base_ = ["../_base_/data.py"]

experiment = dict(
    id="E-20261114-nn-history",
    hypothesis="H-006",  # id from HYPOTHESES.md
    owner="MonoBear123",
    seed=42,
    baseline="E-20261113-lgb-item-stats",    # experiment id to compare with (paired bootstrap on val)
)

# Neural ranker on raw data (src/avito_rank/nn, training/nn.py): candidates (f1..f5, category, item
# embedding) attend to each other and to the history (item embedding, category, event type/source,
# recency) and the user; listwise softmax loss; best step by full val NDCG. No boosting features,
# no statistics, no IDs, no `pos`. Streams all train shards.
nn = dict(
    width=128, layers=2, heads=4, dropout=0.1, candidate_attention=True, loss="listwise_softmax",
    lr=1e-3, weight_decay=1e-4, warmup=1000, max_steps=60000, eval_every=2000, batch_feeds=64,
    neg_per_feed=0, train_files=0, workers=4, device="cuda", amp=True,
)

hooks = [
    dict(type="logger"),
    dict(type="early_stopping", patience=5),
    dict(type="mlflow"),
]
