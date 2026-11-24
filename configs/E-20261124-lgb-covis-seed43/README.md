---
id: E-20261124-lgb-covis-seed43
hypothesis: H-018
status: draft
owner: k0luchiy
created: 2026-11-24
baseline: E-20261124-lgb-covis-full
decision: null
public_ndcg: null
val_ndcg: null
delta: null
delta_ci95: null
---

# E-20261124-lgb-covis-seed43

## Гипотеза

H-018 — seed-разнообразие участников смеси (`cluster-plans` п. 4). Строки те же (data seed 42), меняется только случайность модели.

## Что меняется

`model.params.seed/bagging_seed/feature_fraction_seed = 43` поверх `E-20261124-lgb-covis-full`.

## Критерий успеха (до запуска)

- сам по себе: NDCG в пределах ±0.001 от `lgb-covis-full` (иначе seed нестабилен);
- решение принимается по смеси `E-20261124-blend-covis-seeds`: Δ ≥ +0.0005 к одиночной модели, CI > 0.

## Результаты

<!-- results:start -->
_Заполняется автоматически `tools/train.py`._
<!-- results:end -->

## Выводы и решение

_Заполняется после запуска._
