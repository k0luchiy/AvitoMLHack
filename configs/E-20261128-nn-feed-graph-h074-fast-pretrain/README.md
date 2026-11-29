---
id: E-20261128-nn-feed-graph-h074-fast-pretrain
hypothesis: H-074     # from HYPOTHESES.md
status: done            # draft | running | done | failed | abandoned
owner: k0luchiy
created: 2026-11-28
baseline: E-20261128-nn-feed-graph-h074-pretrain
decision: null           # accepted | rejected | inconclusive
public_ndcg: null        # score on the leaderboard, if submitted (filled by a person)
val_ndcg: 0.37810        # written by tools/train.py
delta: null              # written by tools/train.py (vs baseline)
delta_ci95: null         # written by tools/train.py
---

# E-20261128-nn-feed-graph-h074-fast-pretrain

## Гипотеза

H-074 — двухфазный pretrain → finetune, фаза 1 на GPU-быстром графе.
`typed_edge_bias` выключен (на A100 он давал ~100× замедление), PLE включён после фикса рангов.
Проверяем, что pretrain на 2.39M лент 06–16.09 идёт с нормальной скоростью и даёт
содержательный старт для finetune.

## Что меняется

Относительно `E-20261128-nn-feed-graph-h074-pretrain`: `typed_edge_bias=False`,
`use_numeric_ple=True`, `eval_batch_feeds=64`, `lr=5e-4`, patience 8.
`width=256`, `layers=4`, `heads=8`, окно `train_until="2026-09-17"`, без табличной ветки.

## Критерий успеха

До запуска: первый eval на 25k не позже ~1 часа, pretrain не падает по OOM/таймауту.
Главный критерий — finetune `E-20261128-nn-feed-graph-h074-fast-finetune`.

## Результаты

<!-- results:start -->
_Обновлено автоматически: 2026-11-28T20:36:53, commit `unknown`, артефакты: `/misc/home1/s0084/w/pc/work/runs/E-20261128-nn-feed-graph-h074-fast-pretrain`_

| Метрика | Значение |
|---|---:|
| val NDCG | **0.37810** |
| val NDCG@10 | 0.25370 |
| val NDCG@30 | 0.32270 |
| лучший шаг | 200000 |
| train: лент / строк | 6,378,912 / 500,274,936 |
| признаков | 12 |
| время обучения, с | 24123 |

Срезы val NDCG:

- feed_size: 5-20: 0.5780 (2693), recall@30 1.000, miss@30 0, 21-50: 0.4163 (3286), recall@30 0.963, miss@30 161, 51-100: 0.3384 (3138), recall@30 0.713, miss@30 1392, 101-300: 0.2764 (5306), recall@30 0.405, miss@30 6149
- history: 0: 0.3679 (194), recall@30 0.717, miss@30 70, 1-63: 0.3930 (1760), recall@30 0.735, miss@30 685, 64-255: 0.3809 (8293), recall@30 0.708, miss@30 4597, 256: 0.3667 (4176), recall@30 0.704, miss@30 2350
- n_pos_bin: 1: 0.3724 (10742), recall@30 0.751, miss@30 2675, 2: 0.3776 (2217), recall@30 0.639, miss@30 1601, 3: 0.3940 (726), recall@30 0.547, miss@30 987, 4+: 0.4473 (738), recall@30 0.494, miss@30 2439
<!-- results:end -->

## Выводы и решение

Фаза 1 завершена: **0.37810** на полном val (best step 200k), обучение заняло ~6.7 ч,
PLE не зависал, OOM не было. Это промежуточный результат: решение по H-074 принимается
по finetune `E-20261128-nn-feed-graph-h074-fast-finetune`, который стартовал с этого
чекпоинта и на 25k уже дал 0.38484.
