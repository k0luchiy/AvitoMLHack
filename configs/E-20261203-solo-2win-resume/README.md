---
id: E-20261203-solo-2win-resume
hypothesis: H-080
status: draft
owner: k0luchiy
created: 2026-12-03
baseline: E-20261130-solo-finetune-v2
decision: null
public_ndcg: null
val_ndcg: null
delta: null
delta_ci95: null
---

# E-20261203-solo-2win-resume

## Гипотеза

H-080 — Возобновление прерванного 2-оконного Solo (30k → 60k).

## Почему и что меняется

Прогон `E-20261201-solo-ft-2win` был отменён снаружи на 30k, когда val ещё рос (0.38942 → 0.38957 → 0.38996). Продолжаем с `step_000030000.pt` до 60k с cosine на 60k; EMA/seed при resume исправлены PR #151.

## Критерий успеха (до запуска)

- val NDCG ≥ **0.39096** с нижней границей 95% CI > 0;
- `history=0` ≥ 0.3545;
- иначе H-080 закрывается как rejected.

## Результаты

<!-- results:start -->
_Заполняется автоматически `tools/train.py`._
<!-- results:end -->

## Выводы и решение

Заполняется после завершения.
