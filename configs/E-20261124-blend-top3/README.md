---
id: E-20261124-blend-top3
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

# E-20261124-blend-top3

## Гипотеза

H-018 — смесь непохожих моделей. На 170 шардах `blend-covis` (4 участника) дал 0.3794 — лучший результат истории. Проверяем смесь из трёх полных моделей: item-stats, lgb-covis, cb-covis.

## Что меняется

Только смесь: z-score каждого скора внутри ленты, равные веса, без обучения. Требует готовых `val_pred.parquet` трёх участников.

## Критерий успеха (до запуска)

- val NDCG > лучшего участника (`lgb-covis-full`) с 95% CI > 0;
- не просадка на `n_pos=1` и `feed_size=101-300`.

## Результаты

<!-- results:start -->
_Заполняется автоматически `tools/train.py`._
<!-- results:end -->

## Выводы и решение

_Заполняется после запуска._
