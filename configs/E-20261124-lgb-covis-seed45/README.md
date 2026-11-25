---
id: E-20261124-lgb-covis-seed45
hypothesis: H-018
status: done
owner: k0luchiy
created: 2026-11-24
baseline: E-20261124-lgb-covis-full
decision: inconclusive
public_ndcg: null
val_ndcg: 0.37866
delta: -0.00073
delta_ci95: [-0.00226, 0.00075]
---

# E-20261124-lgb-covis-seed45

## Гипотеза

H-018 — seed-разнообразие участников смеси (`cluster-plans` п. 4). Строки те же (data seed 42), меняется только случайность модели.

## Что меняется

`model.params.seed/bagging_seed/feature_fraction_seed = 45` поверх `E-20261124-lgb-covis-full`.

## Критерий успеха (до запуска)

- сам по себе: NDCG в пределах ±0.001 от `lgb-covis-full` (иначе seed нестабилен);
- решение принимается по смеси `E-20261124-blend-covis-seeds`: Δ ≥ +0.0005 к одиночной модели, CI > 0.

## Результаты

<!-- results:start -->
_Обновлено автоматически: 2026-11-25T01:43:03, commit `3922f2f` (dirty), артефакты: `/misc/home1/s0084/w/pc/work/runs/E-20261124-lgb-covis-seed45`_

| Метрика | Значение |
|---|---:|
| val NDCG | **0.37866** |
| val NDCG@10 | 0.25418 |
| val NDCG@30 | 0.32270 |
| лучший шаг | 500 |
| train: лент / строк | 758,764 / 23,954,214 |
| признаков | 136 |
| время обучения, с | 1833 |
| Δ к `E-20261124-lgb-covis-full` (95% CI) | -0.00073 [-0.00226, +0.00075] |

Срезы val NDCG:

- feed_size: 5-20: 0.5769 (2693), recall@30 1.000, miss@30 0, 21-50: 0.4215 (3286), recall@30 0.962, miss@30 167, 51-100: 0.3373 (3138), recall@30 0.706, miss@30 1425, 101-300: 0.2760 (5306), recall@30 0.401, miss@30 6180
- history: 0: 0.3750 (194), recall@30 0.718, miss@30 73, 1-63: 0.3921 (1760), recall@30 0.735, miss@30 696, 64-255: 0.3816 (8293), recall@30 0.704, miss@30 4634, 256: 0.3673 (4176), recall@30 0.701, miss@30 2369
- n_pos_bin: 1: 0.3749 (10742), recall@30 0.748, miss@30 2708, 2: 0.3726 (2217), recall@30 0.635, miss@30 1619, 3: 0.3873 (726), recall@30 0.543, miss@30 995, 4+: 0.4429 (738), recall@30 0.490, miss@30 2450
<!-- results:end -->

## Выводы и решение

**0.37866**, Δ **−0.00073** [−0.00226, +0.00075] — в пределах шума.

**Решение:** `inconclusive`.
