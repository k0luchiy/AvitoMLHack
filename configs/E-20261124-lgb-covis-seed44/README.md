---
id: E-20261124-lgb-covis-seed44
hypothesis: H-018
status: done
owner: k0luchiy
created: 2026-11-24
baseline: E-20261124-lgb-covis-full
decision: inconclusive
public_ndcg: null
val_ndcg: 0.37941
delta: 0.00002
delta_ci95: [-0.00159, 0.00186]
---

# E-20261124-lgb-covis-seed44

## Гипотеза

H-018 — seed-разнообразие участников смеси (`cluster-plans` п. 4). Строки те же (data seed 42), меняется только случайность модели.

## Что меняется

`model.params.seed/bagging_seed/feature_fraction_seed = 44` поверх `E-20261124-lgb-covis-full`.

## Критерий успеха (до запуска)

- сам по себе: NDCG в пределах ±0.001 от `lgb-covis-full` (иначе seed нестабилен);
- решение принимается по смеси `E-20261124-blend-covis-seeds`: Δ ≥ +0.0005 к одиночной модели, CI > 0.

## Результаты

<!-- results:start -->
_Обновлено автоматически: 2026-11-25T02:05:12, commit `3922f2f` (dirty), артефакты: `/misc/home1/s0084/w/pc/work/runs/E-20261124-lgb-covis-seed44`_

| Метрика | Значение |
|---|---:|
| val NDCG | **0.37941** |
| val NDCG@10 | 0.25451 |
| val NDCG@30 | 0.32366 |
| лучший шаг | 1400 |
| train: лент / строк | 758,764 / 23,954,214 |
| признаков | 136 |
| время обучения, с | 3132 |
| Δ к `E-20261124-lgb-covis-full` (95% CI) | +0.00002 [-0.00159, +0.00186] |

Срезы val NDCG:

- feed_size: 5-20: 0.5772 (2693), recall@30 1.000, miss@30 0, 21-50: 0.4206 (3286), recall@30 0.964, miss@30 161, 51-100: 0.3394 (3138), recall@30 0.711, miss@30 1399, 101-300: 0.2772 (5306), recall@30 0.400, miss@30 6209
- history: 0: 0.3670 (194), recall@30 0.701, miss@30 74, 1-63: 0.3949 (1760), recall@30 0.741, miss@30 681, 64-255: 0.3815 (8293), recall@30 0.705, miss@30 4644, 256: 0.3693 (4176), recall@30 0.702, miss@30 2370
- n_pos_bin: 1: 0.3753 (10742), recall@30 0.749, miss@30 2693, 2: 0.3753 (2217), recall@30 0.638, miss@30 1606, 3: 0.3841 (726), recall@30 0.552, miss@30 975, 4+: 0.4474 (738), recall@30 0.479, miss@30 2495
<!-- results:end -->

## Выводы и решение

**0.37941**, Δ **+0.00002** [−0.00159, +0.00186] — неотличим от covis-full.

**Решение:** `inconclusive`.
