---
id: E-20261203-decv2-pre
hypothesis: H-081
status: draft
owner: k0luchiy
created: 2026-12-03
baseline: E-20261203-decv2-w256-pre-screen
decision: null
public_ndcg: null
val_ndcg: null
delta: null
delta_ci95: null
---

# E-20261203-decv2-pre

## Гипотеза

H-081 — Продолжение победителя `decv2-w256` с 25k до 50k шагов.

## Почему и что меняется

Скрининг w256 дал 0.37910 и лучший шаг ровно на 25k, то есть модель ещё росла. Продолжаем тот же чекпоинт до 50k (25k×128 = 3.2M лент дополнительно), сохраняя `lr=7e-4`, `ema=0.9980`, `B=128`; это база для `decv2-ft`.

## Критерий успеха (до запуска)

- val NDCG ≥ **0.3800** и `history=0` ≥ 0.369;
- время ≤ **4 ч**;
- чекпоинт 50k пригоден для `init_weights` в `decv2-ft`.

## Результаты

<!-- results:start -->
_Заполняется автоматически `tools/train.py`._
<!-- results:end -->

## Выводы и решение

Заполняется после завершения.
