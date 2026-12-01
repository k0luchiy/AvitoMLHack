_base_ = ["../E-20261128-nn-feed-graph-h074-fast-finetune/config.py"]

experiment = dict(
    id="E-20261201-fg-h074-ft-dropout",
    hypothesis="H-082",
    owner="k0luchiy",
    seed=42,
    baseline="E-20261128-nn-feed-graph-h074-fast-finetune",
)

# Структурный dropout: H-узлы 0.15, рёбра U/H/C→H 0.10, хабы категорий 0.10.
checkpoint = dict(save_every=10000, keep_last=2, save_best=True)

nn = dict(
    max_steps=80000,
    eval_every=10000,
    history_node_dropout=0.15,
    graph_edge_dropout=0.10,
    graph_cat_dropout=0.10,
)
