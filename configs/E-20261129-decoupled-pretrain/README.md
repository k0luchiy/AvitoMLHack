---
id: E-20261129-decoupled-pretrain
hypothesis: H-077
status: draft
owner: k0luchiy
created: 2026-11-29
baseline: E-20261128-nn-decoupled-v1
decision: null
public_ndcg: null
val_ndcg: null
delta: null
delta_ci95: null
---

# E-20261129-decoupled-pretrain

## Гипотеза

H-077 — H-077 v2, фаза 1: контентный pretrain `DecoupledTransformerRanker` на 2.39M лент 06–16.09.

## Что меняется

`data.train_from=None`, `train_until="2026-09-17"`, `item_stats=False`,
`extra_feature_versions=[]`, `nn.use_tabular=False`. Архитектура и бюджет претрейна
такие же, как у `h074-fast-pretrain`, но с `Decoupled` вместо `FeedGraph`. Веса и
`checkpoint.pt` сохраняются для фазы 2.

## Критерий успеха (до запуска)

- val NDCG на полном val ≥ **0.37810** ( pretreatment `h074-fast-pretrain`);
- обучение доходит до 200k без OOM/таймаута; `history=0` не проседает.

## Результаты

<!-- results:start -->
_Заполняется автоматически `tools/train.py`._
<!-- results:end -->

## Выводы и решение

Заполняется после завершения.
