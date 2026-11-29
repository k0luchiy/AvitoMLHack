---
id: E-20261129-decoupled-pretrain
hypothesis: H-077
status: done
owner: k0luchiy
created: 2026-11-29
baseline: E-20261128-nn-decoupled-v1
decision: inconclusive
public_ndcg: null
val_ndcg: 0.38109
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
_Обновлено автоматически: 2026-11-29T18:35:06, commit `unknown`, артефакты: `/misc/home1/s0084/w/pc/work/runs/E-20261129-decoupled-pretrain`_

| Метрика | Значение |
|---|---:|
| val NDCG | **0.38109** |
| val NDCG@10 | 0.25796 |
| val NDCG@30 | 0.32509 |
| лучший шаг | 200000 |
| train: лент / строк | 6,378,912 / 500,274,936 |
| признаков | 12 |
| время обучения, с | 35388 |

Срезы val NDCG:

- feed_size: 5-20: 0.5849 (2693), recall@30 1.000, miss@30 0, 21-50: 0.4209 (3286), recall@30 0.969, miss@30 140, 51-100: 0.3391 (3138), recall@30 0.710, miss@30 1401, 101-300: 0.2778 (5306), recall@30 0.396, miss@30 6229
- history: 0: 0.3603 (194), recall@30 0.701, miss@30 75, 1-63: 0.3920 (1760), recall@30 0.735, miss@30 691, 64-255: 0.3840 (8293), recall@30 0.705, miss@30 4643, 256: 0.3717 (4176), recall@30 0.701, miss@30 2361
- n_pos_bin: 1: 0.3759 (10742), recall@30 0.748, miss@30 2706, 2: 0.3776 (2217), recall@30 0.637, miss@30 1610, 3: 0.3985 (726), recall@30 0.552, miss@30 976, 4+: 0.4502 (738), recall@30 0.485, miss@30 2478
<!-- results:end -->

## Выводы и решение

Фаза 1 завершена: **0.38109** @200k, выше контентного `h074-fast-pretrain` (0.37810).
Решение по H-074-аналогу для `Decoupled` принимается в фазе 2 `decoupled-pretrain-ft`.
