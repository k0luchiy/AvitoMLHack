_base_ = ["../E-20261114-nn-history/config.py"]

experiment = dict(
    id="E-20261124-nn-listwise-full",
    hypothesis="H-006",  # transformer on raw embeddings, ListNet/listwise_softmax
    owner="k0luchiy",
    seed=42,
    baseline="E-20261124-lgb-item-stats-full",
)

# The parent already streams all train shards (nn.train_files=0) on CUDA with early stopping.
