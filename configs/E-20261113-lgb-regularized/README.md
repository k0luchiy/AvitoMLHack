---
id: E-20261113-lgb-regularized
hypothesis: H-010     # from HYPOTHESES.md
status: running          # draft | running | done | failed | abandoned
owner: MonoBear123
created: 2026-11-13
baseline: E-20261113-lgb-item-stats
decision: null           # accepted | rejected | inconclusive
public_ndcg: null        # score on the leaderboard, if submitted (filled by a person)
val_ndcg: null           # written by tools/train.py
delta: null              # written by tools/train.py (vs baseline)
delta_ci95: null         # written by tools/train.py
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
_Заполняется автоматически `tools/train.py`._
<!-- results:end -->

## Выводы и решение

Что узнали, принимаем ли изменение, что делать дальше.
