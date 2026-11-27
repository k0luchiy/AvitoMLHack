---
id: E-20261128-nn-feed-graph-h074-finetune
hypothesis: H-074
status: draft
owner: k0luchiy
created: 2026-11-28
baseline: E-20261128-nn-feed-graph-v2-rich
decision: null
public_ndcg: null
val_ndcg: null
delta: null
delta_ci95: null
---

# E-20261128-nn-feed-graph-h074-finetune

## Гипотеза

H-074 (фаза 2): инициализация `256/4/8` графа весами контентного претрейна
(`E-20261128-nn-feed-graph-h074-pretrain`, `strict=False`) с подключением zero-init
`TabularEncoder` на окне `17–19.09` даст ≥ +0.001 к обучению с нуля.

## Что меняется

- Наследует `E-20261128-nn-feed-graph-v2-rich` (окно `17–19.09`, `it_*` до `15.09`, `cf1`, `collab_row_dropout=0.2`);
- `nn`: `width=256`, `layers=4`, `heads=8`, `lr=3e-4`, `weight_decay=0.01`, `warmup=1000`,
  `init_weights="E-20261128-nn-feed-graph-h074-pretrain"`.
- При прохождении гейта `gd1` на кластере подключаются `extra_feature_versions=["cf1", "gd1"]` и 10 колонок `gd1`.

## Критерий успеха

- Δ полного val NDCG ≥ **+0.001** к `v2-rich` (и к обучению `256/4/8` с нуля) с нижней границей 95% CI > 0;
- отсутствие переобучения и просадки на `history=0` / `test` cold-start.

## Результаты

<!-- results:start -->
_Заполняется автоматически `tools/train.py`._
<!-- results:end -->

## Выводы и решение

_Заполняется после запуска._
