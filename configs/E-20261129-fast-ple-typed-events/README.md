---
id: E-20261129-fast-ple-typed-events
hypothesis: H-073
status: draft
owner: k0luchiy
created: 2026-11-29
baseline: E-20261128-nn-feed-graph-v2-fast-ple
decision: null
public_ndcg: null
val_ndcg: null
delta: null
delta_ci95: null
---

# E-20261129-fast-ple-typed-events

## Гипотеза

H-073 — вернуть типизированные рёбра в граф, но через блочные слайсы `[U|H|C|Cat]` вместо
`int64 gather` (было 1482 ms/шаг). Дополнительно на рёбрах `C→H` добавляются bias от
`h_type` (клик/просмотр/избранное) и `h_source` — типы событий раньше не влияли на
внимание, только на начальный токен.

## Что меняется

От baseline `fast-ple` (0.38424): `typed_edge_bias=True`, `lr=5e-4`, `eval_batch_feeds=64`,
`max_steps=200000`, чекпоинты. Всё остальное (PLE, `modern_block`, `collab_row_dropout=0.2`)
наследуется.

## Критерий успеха (до запуска)

- val NDCG ≥ 0.38424 и Δ ≥ +0.001 к `fast-ple` с нижней границей 95% CI > 0;
- скорость ≤ 30 ms/шаг на A100 при `B=8, L=557` (иначе typed bias lại отключается).

## Результаты

<!-- results:start -->
_Заполняется автоматически `tools/train.py`._
<!-- results:end -->

## Выводы и решение

Заполняется после завершения.
