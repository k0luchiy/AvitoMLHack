---
id: E-20261129-blend-h074-fastple
hypothesis: H-076
status: draft
owner: k0luchiy
created: 2026-11-29
baseline: E-20261128-blend-top3-feedgraph500k
decision: null
public_ndcg: null
val_ndcg: null
delta: null
delta_ci95: null
---

# E-20261129-blend-h074-fastple

## Гипотеза

H-076 — Новый бленд трёх семейств: GBDT + `h074-fast-finetune` + `fast-ple`.

## Что меняется

Веса зафиксированы до запуска: **0.5 GBDT + 0.25 h074-fast-ft + 0.25 fast-ple**.
Используются уже сохранённые `val_pred.parquet` — новый бленд не требует GPU.

## Критерий успеха (до запуска)

- val NDCG > **0.38527** (прошлый лучший бленд);
- Δ ≥ +0.001 к прошлому бленду с нижней границей 95% CI > 0;
- без просадки на `n_pos=1` и `feed_size=101–300`.

## Результаты

<!-- results:start -->
_Заполняется автоматически `tools/train.py`._
<!-- results:end -->

## Выводы и решение

Заполняется после завершения.
