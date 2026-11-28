---
id: E-20261128-nn-feed-graph-v2-fast-hstu
hypothesis: H-073     # from HYPOTHESES.md
status: done            # draft | running | done | failed | abandoned
owner: k0luchiy
created: 2026-11-28
baseline: E-20261128-nn-feed-graph-v2-fast-ple
decision: rejected           # accepted | rejected | inconclusive
public_ndcg: null        # score on the leaderboard, if submitted (filled by a person)
val_ndcg: 0.38322        # written by tools/train.py
delta: -0.00102          # written by tools/train.py (vs baseline)
delta_ci95: [-0.00273, 0.00054] # written by tools/train.py
---

# E-20261128-nn-feed-graph-v2-fast-hstu

## Гипотеза

H-073 — pointwise HSTU attention для крупных лент. Проверяет, что HSTU не размывает
softmax на `feed_size=101-300` и даёт прирост к быстрому PLE-графу.

## Что меняется

Относительно `E-20261128-nn-feed-graph-v2-fast-ple`: только `pointwise="hstu"`.
Всё остальное наследуется (`typed_edge_bias=False`, `modern_block=True`, PLE, `lr=5e-4`,
`eval_batch_feeds=64`, patience 8).

## Критерий успеха

До запуска: Δ val NDCG ≥ +0.001 к `v2-fast-ple` с нижней границей 95% CI > 0 **или**
сокращение просадки на `101-300` без ухудшения агрегата больше чем на 0.0005.

## Результаты

<!-- results:start -->
_Обновлено автоматически: 2026-11-28T23:53:03, commit `unknown`, артефакты: `/misc/home1/s0084/w/pc/work/runs/E-20261128-nn-feed-graph-v2-fast-hstu`_

| Метрика | Значение |
|---|---:|
| val NDCG | **0.38322** |
| val NDCG@10 | 0.25957 |
| val NDCG@30 | 0.32799 |
| лучший шаг | 150000 |
| train: лент / строк | 7,286,939 / 567,976,695 |
| признаков | 26 |
| время обучения, с | 32319 |
| Δ к `E-20261128-nn-feed-graph-v2-fast-ple` (95% CI) | -0.00102 [-0.00273, +0.00054] |

Срезы val NDCG:

- feed_size: 5-20: 0.5823 (2693), recall@30 1.000, miss@30 0, 21-50: 0.4260 (3286), recall@30 0.965, miss@30 155, 51-100: 0.3426 (3138), recall@30 0.718, miss@30 1375, 101-300: 0.2797 (5306), recall@30 0.405, miss@30 6164
- history: 0: 0.3587 (194), recall@30 0.703, miss@30 78, 1-63: 0.3947 (1760), recall@30 0.738, miss@30 694, 64-255: 0.3869 (8293), recall@30 0.710, miss@30 4570, 256: 0.3723 (4176), recall@30 0.705, miss@30 2352
- n_pos_bin: 1: 0.3788 (10742), recall@30 0.752, miss@30 2662, 2: 0.3792 (2217), recall@30 0.643, miss@30 1583, 3: 0.3957 (726), recall@30 0.554, miss@30 971, 4+: 0.4475 (738), recall@30 0.486, miss@30 2478
<!-- results:end -->

## Выводы и решение

Отклонено. **0.38322** @150k против **0.38424** у `fast-ple`: Δ **−0.00102**
(95% CI [−0.00273, +0.00054]). HSTU не дал прироста на агрегате и не сократил
просадку на `101-300` (0.2797 против 0.2801), поэтому softmax остаётся основным
вариантом. Ранний останов на 230k: после 150k кривая только проседала.
