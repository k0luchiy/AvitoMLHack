---
id: E-20261201-solo-ft-2win-s43
hypothesis: H-080
status: draft
owner: k0luchiy
created: 2026-12-01
baseline: E-20261201-solo-ft-2win
decision: null
public_ndcg: null
val_ndcg: null
delta: null
delta_ci95: null
---

# E-20261201-solo-ft-2win-s43

## Гипотеза

H-080 — Второй seed двухоконного `Solo` (80k).

## Почему и что меняется

Снижение дисперсии финальной смеси: тот же рецепт 2 окон и 80k, но `seed=43`.

## Критерий успеха (до запуска)

- val NDCG ≥ 0.3900;
- добавление к `solo-ft-2win` в фиксированной смеси даёт Δ ≥ +0.0002 с CI > 0.

## Результаты

<!-- results:start -->
_Заполняется автоматически `tools/train.py`._
<!-- results:end -->

## Выводы и решение

Заполняется после завершения.
