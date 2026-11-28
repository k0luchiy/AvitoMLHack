---
id: E-20261128-nn-feed-graph-v2-fast-ple
hypothesis: H-073     # from HYPOTHESES.md
status: draft            # draft | running | done | failed | abandoned
owner: k0luchiy
created: 2026-11-28
baseline: E-20261128-nn-feed-graph-v2-fixes
decision: null           # accepted | rejected | inconclusive
public_ndcg: null        # score on the leaderboard, if submitted (filled by a person)
val_ndcg: null           # written by tools/train.py
delta: null              # written by tools/train.py (vs baseline)
delta_ci95: null         # written by tools/train.py
---

# E-20261128-nn-feed-graph-v2-fast-ple

## Гипотеза

H-073 — Feed-Graph v2. Быстрый вариант «rich»-конфига: `modern_block` + `collab_row_dropout`
+ in-feed PLE, но **без** `typed_edge_bias`. Проверяет, что PLE и QK-Norm/SwiGLU дают прирост
поверх `v2-fixes` (0.37981), не требуя патологически медленного typed-bias.

## Что меняется

Относительно `E-20261128-nn-feed-graph-v2-fixes`: `modern_block=True`,
`use_numeric_ple=True`, `collab_row_dropout=0.2`, `lr=5e-4`, `eval_batch_feeds=64`.
`typed_edge_bias=False` — A100-бенчмарк показал 1482 ms/шаг при `B=8, L=557` с typed bias
против 10.6 ms без него; сам по себе `modern_block` добавляет только ~3 ms.

PLE-фикс: `_relative_feed_features`/`_category_gap_features` переведены на O(N log N) и
чанки, `_feed_dm_rk` — на sort+searchsorted; тесты в `tests/test_components.py`.

## Критерий успеха

До запуска: val NDCG ≥ 0.382 (выше `v2-tabnorm` 0.38223) и Δ к `v2-fixes` с нижней границей
95% CI > 0; первый eval на 10k не позже ~15 минут.

## Результаты

<!-- results:start -->
_Заполняется автоматически `tools/train.py`._
<!-- results:end -->

## Выводы и решение

Заполняется после завершения.
