---
id: E-20261128-nn-feed-graph-v2-fast-ple
hypothesis: H-073     # from HYPOTHESES.md
status: done            # draft | running | done | failed | abandoned
owner: k0luchiy
created: 2026-11-28
baseline: E-20261128-nn-feed-graph-v2-fixes
decision: accepted           # accepted | rejected | inconclusive
public_ndcg: null        # score on the leaderboard, if submitted (filled by a person)
val_ndcg: 0.38424        # written by tools/train.py
delta: 0.00443           # written by tools/train.py (vs baseline)
delta_ci95: [0.00216, 0.00662] # written by tools/train.py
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
_Обновлено автоматически: 2026-11-28T21:42:19, commit `unknown`, артефакты: `/misc/home1/s0084/w/pc/work/runs/E-20261128-nn-feed-graph-v2-fast-ple`_

| Метрика | Значение |
|---|---:|
| val NDCG | **0.38424** |
| val NDCG@10 | 0.26117 |
| val NDCG@30 | 0.32950 |
| лучший шаг | 150000 |
| train: лент / строк | 7,287,185 / 567,927,628 |
| признаков | 26 |
| время обучения, с | 27947 |
| Δ к `E-20261128-nn-feed-graph-v2-fixes` (95% CI) | +0.00443 [+0.00216, +0.00662] |

Срезы val NDCG:

- feed_size: 5-20: 0.5827 (2693), recall@30 1.000, miss@30 0, 21-50: 0.4277 (3286), recall@30 0.966, miss@30 152, 51-100: 0.3445 (3138), recall@30 0.722, miss@30 1359, 101-300: 0.2801 (5306), recall@30 0.409, miss@30 6112
- history: 0: 0.3641 (194), recall@30 0.715, miss@30 71, 1-63: 0.3980 (1760), recall@30 0.743, miss@30 677, 64-255: 0.3868 (8293), recall@30 0.711, miss@30 4552, 256: 0.3743 (4176), recall@30 0.709, miss@30 2323
- n_pos_bin: 1: 0.3800 (10742), recall@30 0.755, miss@30 2637, 2: 0.3802 (2217), recall@30 0.646, miss@30 1571, 3: 0.3959 (726), recall@30 0.557, miss@30 965, 4+: 0.4467 (738), recall@30 0.490, miss@30 2450
<!-- results:end -->

## Выводы и решение

Принято. **0.38424** на полном val (лучший шаг 150k), Δ к `v2-fixes` **+0.00443**
(95% CI [+0.00216, +0.00662]) — нижняя граница > 0, критерий выполнен.
Это новый лучший одиночный результат: выше `FeedGraph 500k` (0.38368).

Что сработало: PLE после фикса рангов + `modern_block` + `collab_row_dropout=0.2` при
`typed_edge_bias=False`. Сам typed-bias оказался несовместим с GPU (1482 ms/шаг), поэтому
его влияние ещё не измерено — нужен отдельный оптимизированный вариант.
Следующий шаг: добавить `fast-ple` в бленд и проверить Δ ансамбля; отдельно — HSTU
(`fg-fast-hstu`, best 0.38322@150k) как второй участник.
