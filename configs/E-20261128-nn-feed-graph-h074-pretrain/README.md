---
id: E-20261128-nn-feed-graph-h074-pretrain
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

# E-20261128-nn-feed-graph-h074-pretrain

## Гипотеза

H-074 (фаза 1): предобучение контентного бэкбона `FeedGraph v2-rich` масштаба `256/4/8`
на всех 2.39M реальных лентах до `2026-09-17` (`train_until="2026-09-17"`, без `it_*`/`cf_*`)
снизит переобучение контентной части при последующем дообучении на окне `17–19.09`.

## Что меняется

- `data`: `train_from=None`, `train_until="2026-09-17"`, `item_stats=False`, `extra_feature_versions=[]`;
- `nn`: `width=256`, `layers=4`, `heads=8`, `lr=5e-4`, `weight_decay=0.01`, `warmup=2000`,
  `use_tabular=False`, `collab_row_dropout=0.0`, `max_steps=200000`.

## Критерий успеха

Чекпойнт фазы 1 достигает устойчивого контентного качества без табличных фич (ориентир ≥ 0.368)
и служит базой `init_weights` для `E-20261128-nn-feed-graph-h074-finetune`.

## Результаты

<!-- results:start -->
_Заполняется автоматически `tools/train.py`._
<!-- results:end -->

## Выводы и решение

_Заполняется после запуска._
