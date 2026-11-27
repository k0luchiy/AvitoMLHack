---
id: E-20261128-nn-feed-graph-v2-hstu
hypothesis: H-073
status: draft
owner: k0luchiy
created: 2026-11-28
baseline: E-20261128-nn-feed-graph-v2-rich
decision: null
public_ndcg: null
val_ndcg: null
delta: null
delta_ci95: null
---

# E-20261128-nn-feed-graph-v2-hstu

## Гипотеза

H-073 — Шаг D: замена `softmax`-агрегации в `GraphLayer` на стабильный `pointwise="hstu"`
(`silu(scores) / valid_count`) уменьшит размывание внимания на крупных лентах `feed_size=101-300`.

## Что меняется

Один фактор поверх `E-20261128-nn-feed-graph-v2-rich`: `nn.pointwise="hstu"`.

## Критерий успеха

- Улучшение на срезе `feed_size=101-300` без регрессии на `5-20` и `history=0`;
- Δ полного val NDCG > 0 с 95% CI > 0.

## Результаты

<!-- results:start -->
_Заполняется автоматически `tools/train.py`._
<!-- results:end -->

## Выводы и решение

_Заполняется после запуска._
