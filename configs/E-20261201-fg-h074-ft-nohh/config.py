_base_ = ["../E-20261128-nn-feed-graph-h074-fast-finetune/config.py"]

experiment = dict(
    id="E-20261201-fg-h074-ft-nohh",
    hypothesis="H-082",
    owner="k0luchiy",
    seed=42,
    baseline="E-20261128-nn-feed-graph-h074-fast-finetune",
)

# Отключаем H->H рёбра (кроме self-loop): история становится set-энкодером.
checkpoint = dict(save_every=10000, keep_last=2, save_best=True)

nn = dict(
    max_steps=60000,
    eval_every=10000,
    history_self_attention=False,
)
