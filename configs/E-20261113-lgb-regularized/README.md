---
id: E-20261113-lgb-regularized
hypothesis: H-010     # from HYPOTHESES.md
status: done             # draft | running | done | failed | abandoned
owner: MonoBear123
created: 2026-11-13
baseline: E-20261113-lgb-item-stats
decision: inconclusive   # accepted | rejected | inconclusive
public_ndcg: null        # score on the leaderboard, if submitted (filled by a person)
val_ndcg: 0.37118        # written by tools/train.py
delta: -0.00034          # written by tools/train.py (vs baseline)
delta_ci95: [-0.00195, 0.0016] # written by tools/train.py
---

# E-20261113-lgb-regularized — сильнее регуляризация LightGBM

## Гипотеза

H-010 — Сильнее регуляризация (меньший lr, больше min_data_in_leaf, меньше листьев) (общее описание — в `HYPOTHESES.md`).

`E-20261113-lgb-item-stats` выходит на лучший val к 300 деревьям (lr 0.05), дальше val падает, хотя train
продолжает улучшаться: модель подстраивается под то, чем train отличается от val (порядок показа прод-ранкера).
Более грубая модель должна меньше запоминать эти особенности.

## Что меняется

Только параметры LightGBM (данные и признаки — как в `E-20261113-lgb-item-stats`):

| параметр | было | стало |
|---|---:|---:|
| `learning_rate` | 0.05 | 0.03 |
| `num_leaves` | 63 | 31 |
| `min_data_in_leaf` | 200 | 1000 |
| `feature_fraction` | 0.7 | 0.5 |

Один вариант «всё сразу»: если он выиграет, по одной ручке разбирать отдельно.

## Критерий успеха

Δ val NDCG к `E-20261113-lgb-item-stats` ≥ +0.001 и 95% CI не включает 0 — принять; CI целиком ниже 0 — отклонить; иначе неоднозначно.

## Результаты

<!-- results:start -->
_Обновлено автоматически: 2026-11-13T14:35:27, commit `2cd2256`, артефакты: `/home/gintoki/projects/avito/work/runs/E-20261113-lgb-regularized`_

| Метрика | Значение |
|---|---:|
| val NDCG | **0.37118** |
| val NDCG@10 | 0.24506 |
| val NDCG@30 | 0.31376 |
| лучший шаг | 700 |
| train: лент / строк | 251,726 / 7,948,174 |
| признаков | 127 |
| время обучения, с | 582 |
| Δ к `E-20261113-lgb-item-stats` (95% CI) | -0.00034 [-0.00195, +0.00160] |

Срезы val NDCG:

- feed_size: 5-20: 0.5721 (2693), 21-50: 0.4102 (3286), 51-100: 0.3281 (3138), 101-300: 0.2705 (5306)
- history: 0: 0.3744 (194), 1-63: 0.3897 (1760), 64-255: 0.3728 (8293), 256: 0.3601 (4176)
<!-- results:end -->

## Выводы и решение

**Неоднозначно.** val NDCG 0.3712 против 0.3715 у `E-20261113-lgb-item-stats`: Δ −0.0003, 95% CI [−0.0020, +0.0016].
Прироста нет: более грубая модель лишь сдвигает лучший шаг (700 вместо 300) и приходит к тому же уровню.
Плато к 300 деревьям — не переобучение, которое лечится регуляризацией; ограничение — в данных и признаках.
Разбирать ручки по одной смысла нет.
