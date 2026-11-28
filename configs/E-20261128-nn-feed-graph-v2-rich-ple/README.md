---
id: E-20261128-nn-feed-graph-v2-rich-ple
hypothesis: H-073     # from HYPOTHESES.md
status: draft            # draft | running | done | failed | abandoned
owner: k0luchiy
created: 2026-11-28
baseline: E-20261128-nn-feed-graph-v2-rich
decision: null           # accepted | rejected | inconclusive
public_ndcg: null        # score on the leaderboard, if submitted (filled by a person)
val_ndcg: null           # written by tools/train.py
delta: null              # written by tools/train.py (vs baseline)
delta_ci95: null         # written by tools/train.py
---

# E-20261128-nn-feed-graph-v2-rich-ple

## Гипотеза

H-073 — Feed-Graph v2: нормализация/PLE табличной ветки, pointwise (HSTU) для крупных лент и масштаб 256×4.
Эксперимент проверяет, что in-feed PLE-16 (55 числовых признаков, включая `_dm`/`_rk` и
внутрикатегорийный `gapcat`) даёт прирост поверх того же графа без PLE после устранения
зависания на `[B, N, N, F]`-тензорах.

## Что меняется

Относительно `E-20261128-nn-feed-graph-v2-rich` (no-PLE): `use_numeric_ple=True`.
Дополнительно по ТЗ фикса: `eval_batch_feeds=64`, `lr=5e-4` (путь с `fix_init=True` +
`modern_block=True`/QK-Norm) и `early_stopping(patience=8)` для EMA-кривой.
Остальное — `typed_edge_bias`, `modern_block`, `collab_row_dropout=0.2`, `tabular_norm=log1p`.

Код: `perf(feed-graph): compute in-feed ranks in O(N log N)` — `_relative_feed_features`
и `_category_gap_features` в `src/avito_rank/nn/components.py`, `_feed_dm_rk` в
`src/avito_rank/nn/solo_transformer.py`; тесты — `tests/test_components.py`.

## Критерий успеха

До запуска: одиночный val NDCG ≥ 0.382 (выше `v2-tabnorm` 0.38223) **и** Δ к `v2-rich` без PLE
с нижней границей 95% CI > 0. Если PLE не даёт прироста, оставляем no-PLE ветку и не тащим
55 признаков в прод.

## Результаты

<!-- results:start -->
_Заполняется автоматически `tools/train.py`._
<!-- results:end -->

## Выводы и решение

Заполняется после завершения. Отдельно фиксируем: первый eval не позже ~10k шагов,
`step/s` и пик VRAM — чтобы подтвердить, что фикс рангов работает на реальной нагрузке.
