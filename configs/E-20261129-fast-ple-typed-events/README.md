---
id: E-20261129-fast-ple-typed-events
hypothesis: H-073
status: done
owner: k0luchiy
created: 2026-11-29
baseline: E-20261128-nn-feed-graph-v2-fast-ple
decision: rejected
public_ndcg: null
val_ndcg: 0.38337
delta: -0.00087
delta_ci95: [-0.00215, 0.0004]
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
_Обновлено автоматически: 2026-11-29T22:13:50, commit `unknown`, артефакты: `/misc/home1/s0084/w/pc/work/runs/E-20261129-fast-ple-typed-events`_

| Метрика | Значение |
|---|---:|
| val NDCG | **0.38337** |
| val NDCG@10 | 0.26030 |
| val NDCG@30 | 0.32836 |
| лучший шаг | 140000 |
| train: лент / строк | 6,336,545 / 493,804,050 |
| признаков | 26 |
| время обучения, с | 36119 |
| Δ к `E-20261128-nn-feed-graph-v2-fast-ple` (95% CI) | -0.00087 [-0.00215, +0.00040] |

Срезы val NDCG:

- feed_size: 5-20: 0.5813 (2693), recall@30 1.000, miss@30 0, 21-50: 0.4276 (3286), recall@30 0.965, miss@30 155, 51-100: 0.3443 (3138), recall@30 0.720, miss@30 1367, 101-300: 0.2787 (5306), recall@30 0.408, miss@30 6162
- history: 0: 0.3673 (194), recall@30 0.706, miss@30 75, 1-63: 0.3926 (1760), recall@30 0.742, miss@30 683, 64-255: 0.3869 (8293), recall@30 0.710, miss@30 4589, 256: 0.3732 (4176), recall@30 0.708, miss@30 2337
- n_pos_bin: 1: 0.3790 (10742), recall@30 0.755, miss@30 2630, 2: 0.3794 (2217), recall@30 0.641, miss@30 1594, 3: 0.3947 (726), recall@30 0.551, miss@30 977, 4+: 0.4477 (738), recall@30 0.482, miss@30 2483
<!-- results:end -->

## Выводы и решение

Отклонено: **0.38337** @140k, Δ к `fast-ple` **−0.00087** [−0.00215, +0.00040].
Даже быстрый блочный typed bias с `h_type`/`h_source` не дал прироста; основные
конфиги остаются с `typed_edge_bias=False`.
