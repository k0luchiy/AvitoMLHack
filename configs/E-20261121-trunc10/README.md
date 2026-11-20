---
id: E-20261121-trunc10
hypothesis: H-052
status: draft
owner: k0luchiy
created: 2026-11-21
baseline: E-20261116-lgb-item-stats-40
decision: null
public_ndcg: null
val_ndcg: null
delta: null
delta_ci95: null
---

# E-20261121-trunc10

## Гипотеза

H-052 — Оптимизация top-30 recall вместо только полного NDCG. 36.8% позитивов вне top-30 дают ~37.5% positive-side loss. Проверяем, помогает ли смещение lambdarank в сторону верхних позиций.

## Что меняется

Базовый конфиг `E-20261116-lgb-item-stats-40`; `model.params.lambdarank_truncation_level=10` вместо 30. Это точка sweep'а `{10, 30, 100, 300}`; 30 уже представлен baseline.

## Критерий успеха (до запуска)

- `recall@30` растёт, `miss@30` падает;
- `ndcg@30` не проседает;
- общий Δ val NDCG ≥ +0.001, 95% CI не включает 0.

## Результаты

<!-- results:start -->
_Заполняется автоматически `tools/train.py`._
<!-- results:end -->

## Выводы и решение

_Заполняется после запуска._
