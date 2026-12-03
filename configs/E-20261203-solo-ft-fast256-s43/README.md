---
id: E-20261203-solo-ft-fast256-s43
hypothesis: H-083
status: draft
owner: k0luchiy
created: 2026-12-03
baseline: E-20261202-solo-ft-fast256
decision: null
public_ndcg: null
val_ndcg: null
delta: null
delta_ci95: null
---

# E-20261203-solo-ft-fast256-s43

## Гипотеза

H-083 — Второй seed быстрого Solo-файнтюна (seed=43).

## Почему и что меняется

Проверяем дисперсию и получаем второй чекпоинт для ансамбля при том же бюджете 15k×256 (2.2 ч).

## Критерий успеха (до запуска)

- val NDCG ≥ 0.39050;
- within-feed Spearman с seed 42 ≤ 0.995;
- LOO-вклад в `all-diverse` ≥ +0.0001.

## Результаты

<!-- results:start -->
_Заполняется автоматически `tools/train.py`._
<!-- results:end -->

## Выводы и решение

Заполняется после завершения.
