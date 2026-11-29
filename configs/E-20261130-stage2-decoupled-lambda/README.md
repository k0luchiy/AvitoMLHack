---
id: E-20261130-stage2-decoupled-lambda
hypothesis: H-076
status: draft
owner: k0luchiy
created: 2026-11-30
baseline: E-20261130-blend-decoupled-lambda
decision: null
public_ndcg: null
val_ndcg: null
delta: null
delta_ci95: null
---

# E-20261130-stage2-decoupled-lambda

## Гипотеза

H-076 — 5-fold OOF Stage2 поверх нового бленда с `decoupled-lambda` (0.38765 solo).

## Что меняется

Тот же протокол, что у `stage2-h074-fastple`: 5 фолдов, seed 0, 400 раундов с ранним
остановом, `init_score` из `E-20261130-blend-decoupled-lambda`.

## Критерий успеха (до запуска)

- Δ ≥ +0.001 к `E-20261130-blend-decoupled-lambda` с нижней границей 95% CI > 0;
- val NDCG ≥ 0.38626 (текущий лучший point estimate).

## Результаты

<!-- results:start -->
_Заполняется автоматически `tools/train.py`._
<!-- results:end -->

## Выводы и решение

Заполняется после завершения.
