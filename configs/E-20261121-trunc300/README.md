---
id: E-20261121-trunc300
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

# E-20261121-trunc300

## Гипотеза

H-052 — Оптимизация top-30 recall вместо только полного NDCG. Самая глубокая точка sweep'а (300): если полный NDCG выигрывает от учёта всего хвоста, это должно проявиться здесь.

## Что меняется

Базовый конфиг `E-20261116-lgb-item-stats-40`; `model.params.lambdarank_truncation_level=300` вместо 30.

## Критерий успеха (до запуска)

- `recall@30` растёт, `miss@30` падает;
- `ndcg@30` не проседает;
- общий Δ val NDCG ≥ +0.001, 95% CI не включает 0.

Дополнительно: время обучения (ожидается заметно больше базового).

## Результаты

<!-- results:start -->
_Заполняется автоматически `tools/train.py`._
<!-- results:end -->

## Выводы и решение

_Заполняется после запуска._
