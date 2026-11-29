---
id: E-20261130-blend-decoupled-lambda
hypothesis: H-076
status: draft
owner: k0luchiy
created: 2026-11-30
baseline: E-20261128-blend-top3-feedgraph500k
decision: null
public_ndcg: null
val_ndcg: null
delta: null
delta_ci95: null
---

# E-20261130-blend-decoupled-lambda

## Гипотеза

H-076 — Новый бленд с лучшим одиночным `Decoupled` (LambdaNDCG, 0.38765).

## Что меняется

Фиксированные веса до запуска: **0.4 GBDT (`blend-top3`) + 0.4 `decoupled-lambda` (0.38765 @290k)
+ 0.2 `decoupled-v1` (0.38602 @270k)**. Никакого подбора весов на val.

## Критерий успеха (до запуска)

- val NDCG > **0.38626** (текущий лучший point estimate) и > 0.38527 (принятый бленд);
- Δ к `E-20261128-blend-top3-feedgraph500k` с нижней границей 95% CI > 0.

## Результаты

<!-- results:start -->
_Заполняется автоматически `tools/train.py`._
<!-- results:end -->

## Выводы и решение

Заполняется после завершения.
