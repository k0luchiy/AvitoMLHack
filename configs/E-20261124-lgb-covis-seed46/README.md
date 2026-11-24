---
id: E-20261124-lgb-covis-seed46
hypothesis: H-018
status: done
owner: k0luchiy
created: 2026-11-24
baseline: E-20261124-lgb-covis-full
decision: inconclusive
public_ndcg: null
val_ndcg: 0.37792
delta: -0.00147
delta_ci95: [-0.00294, 7e-05]
---

# E-20261124-lgb-covis-seed46

## Гипотеза

H-018 — seed-разнообразие участников смеси (`cluster-plans` п. 4). Строки те же (data seed 42), меняется только случайность модели.

## Что меняется

`model.params.seed/bagging_seed/feature_fraction_seed = 46` поверх `E-20261124-lgb-covis-full`.

## Критерий успеха (до запуска)

- сам по себе: NDCG в пределах ±0.001 от `lgb-covis-full` (иначе seed нестабилен);
- решение принимается по смеси `E-20261124-blend-covis-seeds`: Δ ≥ +0.0005 к одиночной модели, CI > 0.

## Результаты

<!-- results:start -->
_Обновлено автоматически: 2026-11-25T02:52:43, commit `3922f2f` (dirty), артефакты: `/misc/home1/s0084/w/pc/work/runs/E-20261124-lgb-covis-seed46`_

| Метрика | Значение |
|---|---:|
| val NDCG | **0.37792** |
| val NDCG@10 | 0.25321 |
| val NDCG@30 | 0.32136 |
| лучший шаг | 400 |
| train: лент / строк | 758,764 / 23,954,214 |
| признаков | 136 |
| время обучения, с | 1721 |
| Δ к `E-20261124-lgb-covis-full` (95% CI) | -0.00147 [-0.00294, +0.00007] |

Срезы val NDCG:

- feed_size: 5-20: 0.5756 (2693), recall@30 1.000, miss@30 0, 21-50: 0.4188 (3286), recall@30 0.963, miss@30 162, 51-100: 0.3373 (3138), recall@30 0.701, miss@30 1439, 101-300: 0.2763 (5306), recall@30 0.394, miss@30 6242
- history: 0: 0.3634 (194), recall@30 0.697, miss@30 74, 1-63: 0.3930 (1760), recall@30 0.740, miss@30 685, 64-255: 0.3802 (8293), recall@30 0.701, miss@30 4666, 256: 0.3677 (4176), recall@30 0.693, miss@30 2418
- n_pos_bin: 1: 0.3736 (10742), recall@30 0.743, miss@30 2758, 2: 0.3735 (2217), recall@30 0.637, miss@30 1608, 3: 0.3863 (726), recall@30 0.546, miss@30 989, 4+: 0.4463 (738), recall@30 0.482, miss@30 2488
<!-- results:end -->

## Выводы и решение

**0.37792**, Δ **−0.00147** [−0.00294, +0.00007] — в пределах шума, но у нижней границы.

**Решение:** `inconclusive`.
