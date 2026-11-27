---
id: E-20261127-nn-feed-graph-200k
hypothesis: H-065
status: draft
owner: k0luchiy
created: 2026-11-27
baseline: E-20261127-nn-feed-graph-100k
decision: null
public_ndcg: null
val_ndcg: null
delta: null
delta_ci95: null
---

# E-20261127-nn-feed-graph-200k

## Гипотеза

H-065 — гетерогенный граф ленты. 100k-прогон дал **0.37867**, лучший шаг — **100000**
(последний); кривая не вышла на плато. 200k проверяет, продолжается ли рост.

## Что меняется

Только бюджет: `max_steps 100000 → 200000`, `eval_every 10000 → 20000`. Модель, данные,
seed — как у 100k.

## Критерий успеха (до запуска)

- Δ к 100k > 0 и нижняя граница 95% CI > 0;
- solo ≥ 0.375 (на 100k уже 0.37867);
- смесь 0.8×`blend-top3` + 0.2×feedgraph ≥ +0.002 (на 100k уже +0.00222).

## Результаты

<!-- results:start -->
_Заполняется автоматически `tools/train.py`._
<!-- results:end -->

## Выводы и решение

_Заполняется после запуска._
